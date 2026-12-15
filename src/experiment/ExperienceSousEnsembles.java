package experiment;

import classifier.Classifieur;
import classifier.ConfigKnn;
import classifier.Mlp;
import classifier.Svm;
import classifier.VoteMajoritaire;
import evaluation.EvaluationEngine;
import evaluation.ResultatEvaluation;
import io.Affichage;
import model.Dataset;
import model.Methode;

import java.util.ArrayList;
import java.util.HashMap;
import java.util.Arrays;
import java.util.LinkedHashMap;
import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Random;
import java.util.TreeMap;
import java.util.function.Supplier;
import java.util.stream.IntStream;

/**
 * Complément à l'étape 4.b : influence du <b>choix des classes</b> sur le taux de
 * reconnaissance.
 *
 * <p>Le sujet compare les 6, 12 et 18 <i>premières</i> classes. Le taux obtenu sur 6 classes
 * dépend alors des classes S01–S06 : elles peuvent être plus faciles ou plus difficiles que la
 * moyenne, et les classes S13–S18 ne sont jamais étudiées dans un petit problème. On évalue
 * donc chaque approche sur <b>tous</b> les sous-ensembles de C classes parmi 18 :</p>
 * <ul>
 *   <li>C = 6 : C(18,6) = 18 564 sous-ensembles ; C = 12 : C(18,12) = 18 564 ;
 *       C = 18 : un seul (la base complète) ;</li>
 *   <li>pour chacun, T_reco en leave-one-out, paramètres <b>figés</b> (ceux choisis sur les
 *       6 premières classes : aucun réglage n'est refait, sinon chaque sous-ensemble serait
 *       optimiste) ;</li>
 *   <li>on rapporte la distribution (moyenne, écart-type, quartiles, min, max), la valeur des
 *       premières classes et son rang centile dans la distribution ;</li>
 *   <li>pour chaque classe, le taux moyen de ses échantillons sur les sous-ensembles qui la
 *       contiennent : on sait ainsi comment se comporte S16 dans un problème à 6 classes ;</li>
 *   <li>pour chaque <b>échantillon</b> : part des sous-ensembles (contenant sa classe) où il est
 *       bien classé, classe la plus souvent prédite à tort, et décision obtenue avec les premières
 *       classes (si sa classe en fait partie). Le tableau de bord affiche ces résultats quand on
 *       sélectionne une forme.</li>
 * </ul>
 * <p>Approches : k-PPV de chaque méthode et vote simple, de façon exhaustive (rapides) ;
 * SVM et MLP sur CONCAT sur un échantillon aléatoire de sous-ensembles (ils sont réappris à
 * chaque pli : l'exhaustivité prendrait des heures, voire des jours pour le MLP). Le vote
 * pondéré, identique au vote simple en l'absence d'égalité et beaucoup plus lent, n'est pas
 * repris. Les nuées dynamiques (non supervisées) ne sont pas concernées.
 * Les calculs sont répartis sur tous les cœurs (sous-ensembles indépendants).</p>
 */
public final class ExperienceSousEnsembles {

    /** Nombre de sous-ensembles tirés au hasard pour le SVM. */
    static final int TIRAGES_SVM = 200;
    /** Nombre de sous-ensembles tirés au hasard pour le MLP (beaucoup plus lent). */
    static final int TIRAGES_MLP = 30;
    /** Configuration SVM retenue sur CONCAT à l'étape 2.d (grille svm_mlp_grille_6classes.csv). */
    static final double SVM_C = 0.1;
    /** Configuration MLP retenue sur CONCAT à l'étape 2.d : H = 16, λ = 1e-4. */
    static final int MLP_H = 16;
    static final double MLP_LAMBDA = 1e-4;

    private ExperienceSousEnsembles() {
    }

    /** Une approche : nom, fabrique, et sous-ensembles exhaustifs ou tirés au hasard. */
    private record Approche(String nom, Supplier<? extends Classifieur> fabrique, int tirages) {
    }

    /**
     * Exécute l'expérience.
     *
     * @param ctx contexte
     */
    static void executer(Contexte ctx) {
        Dataset complet = ctx.complet();
        int[] toutes = complet.classes();
        int nbTotal = toutes.length;
        Affichage.titre("4.b+  Tous les sous-ensembles de 6 et 12 classes parmi " + nbTotal
                + " (parametres figes, LOOCV)");

        Map<Methode, ConfigKnn> cfg = ctx.meilleuresConfigs();
        List<Approche> approches = new ArrayList<>();
        for (Methode m : Methode.values()) {
            ConfigKnn c = cfg.get(m);
            approches.add(new Approche("kPPV-" + m, () -> c.creer(m), 0));
        }
        approches.add(new Approche("VoteSimple", () -> new VoteMajoritaire(cfg, false), 0));
        approches.add(new Approche("SVM-CONCAT", () -> new Svm(Svm.Noyau.LINEAIRE, SVM_C, 1, Methode.values()),
                TIRAGES_SVM));
        long graine = ctx.graine();
        approches.add(new Approche("MLP-CONCAT", () -> new Mlp(MLP_H, MLP_LAMBDA, ExperienceSvmMlp.EPOQUES,
                ExperienceSvmMlp.PAS, graine, Methode.values()), TIRAGES_MLP));

        // Indice global de chaque échantillon (pour les résultats par échantillon).
        Map<String, Integer> indice = new HashMap<>();
        for (int i = 0; i < complet.taille(); i++) {
            indice.put(complet.get(i).identifiant(), i);
        }

        List<List<Object>> resume = new ArrayList<>();
        List<List<Object>> parClasse = new ArrayList<>();
        List<List<Object>> distribution = new ArrayList<>();
        List<List<Object>> parEchantillon = new ArrayList<>();
        List<List<String>> table = new ArrayList<>();

        for (Approche a : approches) {
            for (int nb : new int[]{6, 12, 18}) {
                List<int[]> sousEnsembles;
                String mode;
                if (nb == nbTotal) {
                    sousEnsembles = List.of(toutes.clone());
                    mode = "unique";
                } else if (a.tirages() == 0) {
                    sousEnsembles = combinaisons(toutes, nb);
                    mode = "exhaustif";
                } else {
                    sousEnsembles = tirages(toutes, nb, a.tirages(), ctx.graine() + nb);
                    mode = "aleatoire";
                }
                // Les premières classes sont toujours évaluées (référence du sujet).
                int[] premieres = Arrays.copyOf(toutes, nb);
                long debut = System.nanoTime();
                Resultat ref = evaluer(a, complet.restreindre(premieres), toutes, indice);
                Resultat[] res = sousEnsembles.parallelStream()
                        .map(s -> evaluer(a, complet.restreindre(s), toutes, indice))
                        .toArray(Resultat[]::new);
                double secondes = (System.nanoTime() - debut) / 1e9;

                double[] taux = Arrays.stream(res).mapToDouble(Resultat::taux).sorted().toArray();
                double moy = Arrays.stream(taux).average().orElse(0);
                double et = taux.length > 1 ? Math.sqrt(Arrays.stream(taux).map(t -> (t - moy) * (t - moy)).sum()
                        / (taux.length - 1)) : 0;
                // Rang centile des premières classes : part des sous-ensembles de taux strictement
                // inférieur + moitié des ex-aequo.
                long inf = Arrays.stream(taux).filter(t -> t < ref.taux() - 1e-12).count();
                long eg = Arrays.stream(taux).filter(t -> Math.abs(t - ref.taux()) <= 1e-12).count();
                double centile = (inf + 0.5 * eg) / taux.length;
                resume.add(List.of(a.nom(), nb, mode, taux.length, moy, et, taux[0], quantile(taux, 0.25),
                        quantile(taux, 0.5), quantile(taux, 0.75), taux[taux.length - 1], ref.taux(), centile, secondes));
                table.add(List.of(a.nom(), Integer.toString(nb), mode + " (" + taux.length + ")",
                        Affichage.pct(moy) + " ± " + Affichage.pct(et),
                        Affichage.pct(taux[0]) + " - " + Affichage.pct(taux[taux.length - 1]),
                        Affichage.pct(ref.taux()),
                        String.format(Locale.ROOT, "%.0f", 100 * centile),
                        String.format(Locale.ROOT, "%.1f", secondes)));

                // Distribution des taux (valeurs discrètes : bons / n).
                TreeMap<Double, Integer> hist = new TreeMap<>();
                for (double t : taux) {
                    hist.merge(Math.round(t * 1e6) / 1e6, 1, Integer::sum);
                }
                hist.forEach((t, n) -> distribution.add(List.of(a.nom(), nb, t, n)));

                // Taux par classe, moyenné sur les sous-ensembles qui la contiennent.
                long[] bons = new long[nbTotal];
                long[] testes = new long[nbTotal];
                for (Resultat r : res) {
                    for (int c = 0; c < nbTotal; c++) {
                        bons[c] += r.bons()[c];
                        testes[c] += r.testes()[c];
                    }
                }
                for (int c = 0; c < nbTotal; c++) {
                    if (testes[c] > 0) {
                        parClasse.add(List.of(a.nom(), nb, toutes[c], (double) bons[c] / testes[c],
                                testes[c] / Math.max(1, complet.effectifClasse(toutes[c]))));
                    }
                }
                // Résultats par échantillon : part des sous-ensembles où il est bien classé,
                // classe la plus souvent prédite à tort, décision avec les premières classes.
                int n = complet.taille();
                int[] testesE = new int[n];
                int[] corrects = new int[n];
                int[][] predites = new int[n][nbTotal];
                for (Resultat r : res) {
                    for (int t = 0; t < r.globaux().length; t++) {
                        int g = r.globaux()[t];
                        testesE[g]++;
                        int p = Arrays.binarySearch(toutes, r.predites()[t]);
                        predites[g][p]++;
                        if (r.predites()[t] == complet.get(g).classe()) {
                            corrects[g]++;
                        }
                    }
                }
                int[] decisionPremieres = new int[n];
                for (int t = 0; t < ref.globaux().length; t++) {
                    decisionPremieres[ref.globaux()[t]] = ref.predites()[t];
                }
                for (int g = 0; g < n; g++) {
                    if (testesE[g] == 0) {
                        continue;
                    }
                    int vraie = complet.get(g).classe();
                    int erreur = -1;
                    for (int c = 0; c < nbTotal; c++) {
                        if (toutes[c] != vraie && predites[g][c] > 0
                                && (erreur < 0 || predites[g][c] > predites[g][erreur])) {
                            erreur = c;
                        }
                    }
                    parEchantillon.add(List.of(a.nom(), nb, complet.get(g).identifiant(), testesE[g], corrects[g],
                            (double) corrects[g] / testesE[g],
                            erreur < 0 ? "" : toutes[erreur], erreur < 0 ? 0.0 : (double) predites[g][erreur] / testesE[g],
                            decisionPremieres[g] == 0 ? "" : decisionPremieres[g]));
                }
                System.out.println(String.format(Locale.ROOT, "[%s] %2d classes : %s, %d sous-ensembles, %.1f s",
                        a.nom(), nb, mode, taux.length, secondes));
            }
        }
        Affichage.sousTitre("Distribution de T_reco selon le choix des classes (centile = rang des premieres classes)");
        Affichage.afficherTableau(List.of("approche", "classes", "sous-ensembles", "moyenne ± ecart-type",
                "min - max", "premieres", "centile", "s"), table);
        System.out.println("Lecture : centile 90 = les premieres classes font mieux que 90 % des choix possibles.");

        ctx.csv().ecrire("sous_ensembles_resume.csv", List.of("approche", "nb_classes", "mode", "nb_sous_ensembles",
                "T_reco_moyen", "ecart_type", "T_reco_min", "q25", "mediane", "q75", "T_reco_max",
                "T_reco_premieres", "centile_premieres", "duree_s"), resume);
        ctx.csv().ecrire("sous_ensembles_par_classe.csv", List.of("approche", "nb_classes", "classe",
                "T_reco_classe", "nb_sous_ensembles_contenant"), parClasse);
        ctx.csv().ecrire("sous_ensembles_par_echantillon.csv", List.of("approche", "nb_classes", "echantillon",
                "nb_sous_ensembles", "nb_corrects", "taux", "erreur_principale", "part_erreur_principale",
                "decision_premieres"), parEchantillon);
        ctx.csv().ecrire("sous_ensembles_distribution.csv", List.of("approche", "nb_classes", "T_reco",
                "nb_sous_ensembles"), distribution);
    }

    /**
     * Résultat d'une évaluation LOOCV sur un sous-ensemble : taux global ; pour chaque classe
     * de la base complète, nombre d'échantillons testés et bien classés ; pour chaque
     * échantillon testé, son indice dans la base complète et la classe prédite.
     */
    private record Resultat(double taux, int[] bons, int[] testes, int[] globaux, int[] predites) {
    }

    private static Resultat evaluer(Approche a, Dataset d, int[] toutes, Map<String, Integer> indice) {
        ResultatEvaluation r = EvaluationEngine.leaveOneOut(a.nom(), a.fabrique(), d);
        int[] bons = new int[toutes.length];
        int[] testes = new int[toutes.length];
        int[] globaux = new int[r.vraies().length];
        int[] predites = new int[r.vraies().length];
        for (int i = 0; i < r.vraies().length; i++) {
            globaux[i] = indice.get(d.get(i).identifiant());
            predites[i] = r.predictions()[i].classe();
            int c = Arrays.binarySearch(toutes, r.vraies()[i]);
            testes[c]++;
            if (r.predictions()[i].classe() == r.vraies()[i]) {
                bons[c]++;
            }
        }
        return new Resultat(r.tauxReconnaissance(), bons, testes, globaux, predites);
    }

    /** Toutes les combinaisons de k classes parmi celles données (ordre lexicographique). */
    static List<int[]> combinaisons(int[] classes, int k) {
        List<int[]> r = new ArrayList<>();
        int n = classes.length;
        for (int masque = 0; masque < (1 << n); masque++) {
            if (Integer.bitCount(masque) == k) {
                int[] s = new int[k];
                for (int i = 0, p = 0; i < n; i++) {
                    if ((masque & (1 << i)) != 0) {
                        s[p++] = classes[i];
                    }
                }
                r.add(s);
            }
        }
        return r;
    }

    /** {@code nb} sous-ensembles distincts de k classes tirés uniformément (graine fixée). */
    static List<int[]> tirages(int[] classes, int k, int nb, long graine) {
        Random alea = new Random(graine);
        Map<String, int[]> vus = new LinkedHashMap<>();
        int n = classes.length;
        while (vus.size() < nb) {
            int[] perm = IntStream.range(0, n).toArray();
            for (int i = n - 1; i > 0; i--) {
                int j = alea.nextInt(i + 1);
                int t = perm[i];
                perm[i] = perm[j];
                perm[j] = t;
            }
            int[] s = new int[k];
            for (int i = 0; i < k; i++) {
                s[i] = classes[perm[i]];
            }
            Arrays.sort(s);
            vus.putIfAbsent(Arrays.toString(s), s);
        }
        return new ArrayList<>(vus.values());
    }

    /** Quantile empirique (interpolation linéaire) d'un tableau trié. */
    private static double quantile(double[] trie, double q) {
        double pos = q * (trie.length - 1);
        int i = (int) Math.floor(pos);
        int j = Math.min(trie.length - 1, i + 1);
        return trie[i] + (pos - i) * (trie[j] - trie[i]);
    }
}
