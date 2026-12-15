package experiment;

import classifier.BayesGaussien;
import classifier.ConfigKnn;
import classifier.KnnAuto;
import classifier.Prediction;
import classifier.VoteMajoritaire;
import evaluation.Decoupage;
import evaluation.EvaluationEngine;
import evaluation.Pli;
import io.Affichage;
import model.Dataset;
import model.Echantillon;
import model.Methode;

import java.util.ArrayList;
import java.util.List;
import java.util.Map;

/**
 * Extensions (au-delà du sujet), toutes évaluées en leave-one-out sur 6, 12 et 18 classes :
 * <ol>
 *   <li>classifieur bayésien gaussien naïf, comparé au k-PPV retenu ;</li>
 *   <li>choix automatique de k par validation imbriquée ;</li>
 *   <li>classe de rejet (C0) pour le vote : rejet d'ambiguïté si moins de s méthodes sur 5
 *       sont d'accord ; on mesure T_reco, T_conf, T_rej et la fiabilité.</li>
 * </ol>
 */
public final class ExperienceExtensions {

    private static final int[] TAILLES = {6, 12, 18};

    private ExperienceExtensions() {
    }

    static void executer(Contexte ctx) {
        bayes(ctx);
        kAuto(ctx);
        rejet(ctx);
    }

    /** 1. Bayes gaussien (variance par classe / commune) contre le k-PPV retenu. */
    private static void bayes(Contexte ctx) {
        Affichage.titre("Extension 1  Classifieur bayesien gaussien (naif) vs k-PPV");
        Map<Methode, ConfigKnn> cfg = ctx.meilleuresConfigs();
        List<List<Object>> csv = new ArrayList<>();
        List<List<String>> table = new ArrayList<>();
        for (Methode m : Methode.values()) {
            for (int nb : TAILLES) {
                Dataset d = ctx.classes(nb);
                double knn = EvaluationEngine.leaveOneOut("knn", () -> cfg.get(m).creer(m), d).tauxReconnaissance();
                double bp = EvaluationEngine.leaveOneOut("bayes", () -> new BayesGaussien(m, false), d).tauxReconnaissance();
                double bc = EvaluationEngine.leaveOneOut("bayesC", () -> new BayesGaussien(m, true), d).tauxReconnaissance();
                csv.add(List.of(m, nb, knn, bp, bc));
                table.add(List.of(m.name(), String.valueOf(nb), Affichage.pct(knn), Affichage.pct(bp), Affichage.pct(bc)));
            }
        }
        Affichage.afficherTableau(List.of("methode", "classes", "k-PPV", "Bayes (var. classe)", "Bayes (var. commune)"), table);
        ctx.csv().ecrire("extensions_bayes.csv",
                List.of("methode", "nb_classes", "T_reco_knn", "T_reco_bayes_var_classe", "T_reco_bayes_var_commune"), csv);
    }

    /** 2. k choisi automatiquement (validation imbriquée) contre le k fixé sur 6 classes. */
    private static void kAuto(Contexte ctx) {
        Affichage.titre("Extension 2  Choix automatique de k (leave-one-out interne)");
        Map<Methode, ConfigKnn> cfg = ctx.meilleuresConfigs();
        List<List<Object>> csv = new ArrayList<>();
        List<List<String>> table = new ArrayList<>();
        for (Methode m : Methode.values()) {
            for (int nb : TAILLES) {
                Dataset d = ctx.classes(nb);
                Map<Integer, Integer> choix = KnnAuto.nouveauCompteur();
                double fixe = EvaluationEngine.leaveOneOut("knn", () -> cfg.get(m).creer(m), d).tauxReconnaissance();
                double auto = EvaluationEngine.leaveOneOut("auto", () -> new KnnAuto(m, cfg.get(m), choix), d)
                        .tauxReconnaissance();
                csv.add(List.of(m, nb, cfg.get(m).k(), fixe, auto, choix.toString().replace(",", ";")));
                table.add(List.of(m.name(), String.valueOf(nb), Affichage.pct(fixe), Affichage.pct(auto), choix.toString()));
            }
        }
        Affichage.afficherTableau(List.of("methode", "classes", "k fixe", "k auto", "k choisis (k=nb de plis)"), table);
        ctx.csv().ecrire("extensions_k_auto.csv",
                List.of("methode", "nb_classes", "k_fixe", "T_reco_k_fixe", "T_reco_k_auto", "k_choisis"), csv);
    }

    /** 3. Vote simple avec rejet d'ambiguïté : accord minimum s ∈ {aucun, 3, 4, 5} sur 5 méthodes. */
    private static void rejet(Contexte ctx) {
        Affichage.titre("Extension 3  Classe de rejet pour le vote (accord minimum s/5)");
        Map<Methode, ConfigKnn> cfg = ctx.meilleuresConfigs();
        int[] seuils = {0, 3, 4, 5};
        List<List<Object>> csv = new ArrayList<>();
        List<List<String>> table = new ArrayList<>();
        for (int nb : TAILLES) {
            Dataset d = ctx.classes(nb);
            // Pour chaque forme (en test, LOOCV) : décision du vote et nombre de méthodes d'accord.
            int n = d.taille();
            int[] decision = new int[n];
            int[] accord = new int[n];
            for (Pli pli : Decoupage.leaveOneOut(n)) {
                VoteMajoritaire vote = new VoteMajoritaire(cfg, false);
                vote.entrainer(d.sousListe(pli.apprentissage()));
                for (int i : pli.test()) {
                    Echantillon x = d.get(i);
                    decision[i] = vote.predire(x).classe();
                    int a = 0;
                    for (Prediction p : vote.predictionsIndividuelles(x).values()) {
                        if (p.classe() == decision[i]) {
                            a++;
                        }
                    }
                    accord[i] = a;
                }
            }
            for (int s : seuils) {
                int bons = 0;
                int faux = 0;
                int rejets = 0;
                for (int i = 0; i < n; i++) {
                    if (accord[i] < s) {
                        rejets++;                         // forme envoyée dans C0
                    } else if (decision[i] == d.get(i).classe()) {
                        bons++;
                    } else {
                        faux++;
                    }
                }
                double treco = (double) bons / n;
                double tconf = (double) faux / n;
                double trej = (double) rejets / n;
                double fiab = rejets == n ? 1.0 : treco / (1 - trej); // T_reco / (1 − T_rej)
                String nomSeuil = s == 0 ? "sans rejet" : "accord >= " + s + "/5";
                csv.add(List.of(nb, nomSeuil, treco, tconf, trej, fiab));
                table.add(List.of(String.valueOf(nb), nomSeuil, Affichage.pct(treco), Affichage.pct(tconf),
                        Affichage.pct(trej), Affichage.pct(fiab)));
            }
        }
        Affichage.afficherTableau(List.of("classes", "seuil", "T_reco", "T_conf", "T_rej", "fiabilite"), table);
        ctx.csv().ecrire("extensions_rejet.csv",
                List.of("nb_classes", "seuil", "T_reco", "T_conf", "T_rej", "fiabilite"), csv);
    }
}
