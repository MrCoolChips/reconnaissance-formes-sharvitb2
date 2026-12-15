package experiment;

import classifier.Classifieur;
import classifier.Mlp;
import classifier.Svm;
import evaluation.EvaluationEngine;
import evaluation.MatriceConfusion;
import evaluation.ResultatEvaluation;
import io.Affichage;
import model.Dataset;
import model.Methode;

import java.util.ArrayList;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.function.Function;

/**
 * Expérience 2.d (facultative) : SVM et MLP, implémentés en Java sans bibliothèque.
 *
 * <ol>
 *   <li>Grille d'hyperparamètres évaluée en leave-one-out sur les 6 premières classes, pour
 *       chaque méthode M et pour la concaténation CONCAT des cinq descripteurs ;</li>
 *   <li>sélection de la meilleure configuration par représentation (à T_reco égal, la plus
 *       simple, c.-à-d. la première de la grille) ; matrice de confusion et P/R/F1 ;</li>
 *   <li>influence du protocole de découpage (LOOCV, K plis stratifiés) ;</li>
 *   <li>passage à 12 et 18 classes avec les configurations retenues.</li>
 * </ol>
 *
 * <p>Remarque : comme pour les k-PPV, les hyperparamètres sont choisis sur le même
 * leave-one-out que celui qui sert à l'évaluation sur 6 classes ; le taux obtenu est donc
 * légèrement optimiste. Les résultats sur 12 et 18 classes, obtenus avec les paramètres
 * figés sur 6 classes, n'ont pas ce biais.</p>
 */
public final class ExperienceSvmMlp {

    /** Valeurs de C pour le noyau linéaire. */
    static final double[] C_LINEAIRE = {0.1, 1, 10};
    /** Valeurs de C pour le noyau RBF. */
    static final double[] C_RBF = {1, 10, 100};
    /** Facteurs de γ (γ = facteur / d). */
    static final double[] GAMMAS = {0.25, 1, 4};
    /** Nombres de neurones cachés du MLP. */
    static final int[] CACHES = {16, 64};
    /** Coefficients de régularisation L2 du MLP. */
    static final double[] LAMBDAS = {1e-4, 1e-2};
    /** Nombre d'époques et pas d'apprentissage du MLP. */
    static final int EPOQUES = 150;
    static final double PAS = 0.01;

    private ExperienceSvmMlp() {
    }

    /** Représentation : une méthode ou la concaténation des cinq. */
    private record Representation(String nom, Methode[] methodes) {
    }

    /** Une configuration de la grille : description + fabrique pour une représentation. */
    private record Config(String famille, String description, Function<Methode[], Classifieur> fabrique) {
    }

    /**
     * Exécute l'expérience.
     *
     * @param ctx contexte
     */
    static void executer(Contexte ctx) {
        Dataset d6 = ctx.classes(6);
        Affichage.titre("2.d  SVM et MLP (facultatif) - 6 classes (" + d6.taille() + " echantillons), LOOCV");
        List<Representation> reps = new ArrayList<>();
        for (Methode m : Methode.values()) {
            reps.add(new Representation(m.name(), new Methode[]{m}));
        }
        reps.add(new Representation("CONCAT", Methode.values()));

        Map<String, List<Config>> familles = new LinkedHashMap<>();
        familles.put("SVM", grilleSvm());
        familles.put("MLP", grilleMlp(ctx.graine()));

        List<List<Object>> csvGrille = new ArrayList<>();
        List<List<Object>> csvResume = new ArrayList<>();
        List<List<Object>> csvProt = new ArrayList<>();
        List<List<Object>> csvEchelle = new ArrayList<>();
        // Meilleure configuration retenue par famille et représentation.
        Map<String, Map<String, Config>> retenues = new LinkedHashMap<>();

        for (Map.Entry<String, List<Config>> fam : familles.entrySet()) {
            String famille = fam.getKey();
            List<Config> grille = fam.getValue();
            Map<String, Config> meilleures = new LinkedHashMap<>();
            double[][] taux = new double[grille.size()][reps.size()];

            // 1) Grille.
            for (int r = 0; r < reps.size(); r++) {
                Representation rep = reps.get(r);
                double best = -1;
                for (int g = 0; g < grille.size(); g++) {
                    Config cfg = grille.get(g);
                    ResultatEvaluation res = EvaluationEngine.leaveOneOut(famille,
                            () -> cfg.fabrique().apply(rep.methodes()), d6);
                    taux[g][r] = res.tauxReconnaissance();
                    csvGrille.add(List.of(famille, rep.nom(), cfg.description(), res.tauxReconnaissance(),
                            res.matrice().f1Macro(), res.dureeMs()));
                    if (taux[g][r] > best + 1e-12) {
                        best = taux[g][r];
                        meilleures.put(rep.nom(), cfg);
                    }
                }
            }
            retenues.put(famille, meilleures);
            Affichage.sousTitre("Grille " + famille + " : T_reco LOOCV (6 classes)");
            List<String> entete = new ArrayList<>(List.of("configuration"));
            reps.forEach(r -> entete.add(r.nom()));
            List<List<String>> lignes = new ArrayList<>();
            for (int g = 0; g < grille.size(); g++) {
                List<String> l = new ArrayList<>(List.of(grille.get(g).description()));
                for (int r = 0; r < reps.size(); r++) {
                    l.add(Affichage.pct(taux[g][r]));
                }
                lignes.add(l);
            }
            Affichage.afficherTableau(entete, lignes);

            // 2) Configurations retenues : matrice de confusion et métriques.
            List<List<String>> resume = new ArrayList<>();
            for (Representation rep : reps) {
                Config cfg = meilleures.get(rep.nom());
                ResultatEvaluation res = EvaluationEngine.leaveOneOut(famille,
                        () -> cfg.fabrique().apply(rep.methodes()), d6);
                MatriceConfusion mc = res.matrice();
                String suffixe = famille.toLowerCase(Locale.ROOT) + "_" + rep.nom() + "_6classes.csv";
                ctx.csv().ecrire(famille.toLowerCase(Locale.ROOT) + "_confusion_" + rep.nom() + "_6classes.csv",
                        mc.enteteCsv(), mc.lignesCsv());
                ctx.csv().ecrire("metriques_" + suffixe, MatriceConfusion.enteteMetriques(), mc.lignesMetriques());
                if (rep.nom().equals("CONCAT")) {
                    Affichage.sousTitre(famille + " retenu sur CONCAT : " + cfg.description());
                    System.out.print(mc.formater());
                }
                csvResume.add(List.of(famille, rep.nom(), cfg.description(), mc.tauxReconnaissance(),
                        mc.precisionMacro(), mc.rappelMacro(), mc.f1Macro(), res.dureeMs()));
                resume.add(List.of(rep.nom(), cfg.description(), Affichage.pct(mc.tauxReconnaissance()),
                        Affichage.f4(mc.precisionMacro()), Affichage.f4(mc.rappelMacro()),
                        Affichage.f4(mc.f1Macro()), String.format(Locale.ROOT, "%.0f", res.dureeMs())));
            }
            Affichage.sousTitre("Resume " + famille + " (configurations retenues, 6 classes, LOOCV)");
            Affichage.afficherTableau(List.of("representation", "config", "T_reco", "P_macro", "R_macro",
                    "F1_macro", "ms"), resume);
        }

        // 3) Influence du protocole (représentation CONCAT et meilleure méthode seule).
        Affichage.sousTitre("Influence du protocole de decoupage (SVM / MLP, configurations retenues)");
        for (Map.Entry<String, Map<String, Config>> fam : retenues.entrySet()) {
            for (String nomRep : List.of("ART", "CONCAT")) {
                Representation rep = reps.stream().filter(r -> r.nom().equals(nomRep)).findFirst().orElseThrow();
                Config cfg = fam.getValue().get(nomRep);
                csvProt.addAll(Protocoles.comparer(fam.getKey() + "-" + nomRep,
                        () -> cfg.fabrique().apply(rep.methodes()), d6, ctx.graine()));
            }
        }
        Protocoles.afficher(csvProt);

        // 4) Passage à 12 et 18 classes (paramètres figés sur 6 classes).
        Affichage.sousTitre("SVM / MLP : T_reco LOOCV pour 6 / 12 / 18 classes (configurations retenues)");
        List<List<String>> table = new ArrayList<>();
        for (Map.Entry<String, Map<String, Config>> fam : retenues.entrySet()) {
            for (Representation rep : reps) {
                Config cfg = fam.getValue().get(rep.nom());
                String nom = fam.getKey() + "-" + rep.nom();
                List<String> l = new ArrayList<>(List.of(nom, cfg.description()));
                List<String> temps = new ArrayList<>();
                for (int nb : new int[]{6, 12, 18}) {
                    Dataset d = ctx.classes(nb);
                    ResultatEvaluation res = EvaluationEngine.leaveOneOut(nom,
                            () -> cfg.fabrique().apply(rep.methodes()), d);
                    csvEchelle.add(List.of(nom, cfg.description(), nb, d.taille(), res.tauxReconnaissance(),
                            res.matrice().f1Macro(), res.dureeMs()));
                    l.add(Affichage.pct(res.tauxReconnaissance()));
                    temps.add(String.format(Locale.ROOT, "%.0f", res.dureeMs()));
                }
                l.add(String.join(" / ", temps));
                table.add(l);
            }
        }
        Affichage.afficherTableau(List.of("approche", "config", "6 classes", "12 classes", "18 classes",
                "ms LOOCV"), table);

        ctx.csv().ecrire("svm_mlp_grille_6classes.csv",
                List.of("famille", "representation", "config", "T_reco", "F1_macro", "duree_ms"), csvGrille);
        ctx.csv().ecrire("svm_mlp_resume_6classes.csv", List.of("famille", "representation", "config",
                "T_reco", "P_macro", "R_macro", "F1_macro", "duree_ms"), csvResume);
        ctx.csv().ecrire("svm_mlp_protocoles_6classes.csv", Protocoles.entete(), csvProt);
        ctx.csv().ecrire("svm_mlp_echelle_6_12_18.csv", List.of("approche", "config", "nb_classes", "n",
                "T_reco_LOOCV", "F1_macro_LOOCV", "duree_ms_LOOCV"), csvEchelle);
    }

    /** Grille SVM : noyau linéaire puis RBF, du plus simple au plus complexe. */
    private static List<Config> grilleSvm() {
        List<Config> g = new ArrayList<>();
        for (double c : C_LINEAIRE) {
            Svm modele = new Svm(Svm.Noyau.LINEAIRE, c, 1, Methode.ART);
            g.add(new Config("SVM", modele.description(), m -> new Svm(Svm.Noyau.LINEAIRE, c, 1, m)));
        }
        for (double gamma : GAMMAS) {
            for (double c : C_RBF) {
                Svm modele = new Svm(Svm.Noyau.RBF, c, gamma, Methode.ART);
                g.add(new Config("SVM", modele.description(), m -> new Svm(Svm.Noyau.RBF, c, gamma, m)));
            }
        }
        return g;
    }

    /** Grille MLP : nombre de neurones cachés × régularisation. */
    private static List<Config> grilleMlp(long graine) {
        List<Config> g = new ArrayList<>();
        for (int h : CACHES) {
            for (double l : LAMBDAS) {
                Mlp modele = new Mlp(h, l, EPOQUES, PAS, graine, Methode.ART);
                g.add(new Config("MLP", modele.description(), m -> new Mlp(h, l, EPOQUES, PAS, graine, m)));
            }
        }
        return g;
    }
}
