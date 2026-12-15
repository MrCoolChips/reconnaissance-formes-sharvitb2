package classifier;

import model.Echantillon;
import model.Methode;

import java.util.Arrays;
import java.util.List;

/**
 * Extension : classifieur bayésien à densités gaussiennes (cours RF3 / RF4).
 *
 * <p>Chaque classe ω_i est modélisée par une loi normale p(x | ω_i) = N(μ_i, Σ_i). La règle
 * de Bayes (erreur minimale) choisit la classe qui maximise la fonction discriminante</p>
 * <pre>
 *   g_i(x) = ln p(x | ω_i) + ln P(ω_i)
 * </pre>
 * <p>Avec 11 exemples par classe et jusqu'à 100 composantes, une matrice de covariance
 * complète serait singulière : on suppose les composantes indépendantes (Σ_i diagonale,
 * « Bayes naïf ») :</p>
 * <pre>
 *   g_i(x) = ln P(ω_i) − ½ Σ_j [ ln(2π σ²_ij) + (x_j − μ_ij)² / σ²_ij ]
 * </pre>
 * <p>Deux variantes : variances propres à chaque classe (σ²_ij), ou variance commune à toutes
 * les classes (σ²_j = moyenne des σ²_ij), modèle plus simple et plus robuste avec peu
 * d'exemples. Les vecteurs sont d'abord centrés-réduits (z-score estimé sur l'apprentissage).</p>
 */
public final class BayesGaussien implements Classifieur {

    /** Variance minimale : évite une division par zéro sur une composante constante. */
    private static final double VARIANCE_MIN = 1e-2;

    private final Methode methode;
    private final boolean varianceCommune;

    private Normaliseur normaliseur;
    private int[] classes;
    private double[][] moyenne;   // μ_ij
    private double[][] variance;  // σ²_ij
    private double[] logPrior;    // ln P(ω_i)

    /**
     * @param methode         méthode de description utilisée
     * @param varianceCommune vrai : une seule variance par composante, partagée par les classes
     */
    public BayesGaussien(Methode methode, boolean varianceCommune) {
        this.methode = methode;
        this.varianceCommune = varianceCommune;
    }

    @Override
    public void entrainer(List<Echantillon> apprentissage) {
        List<double[]> brut = apprentissage.stream().map(e -> e.vecteur(methode)).toList();
        normaliseur = Normaliseur.ajuster(TypeNormalisation.ZSCORE, brut);
        double[][] x = brut.stream().map(normaliseur::appliquer).toArray(double[][]::new);
        int[] etiquettes = apprentissage.stream().mapToInt(Echantillon::classe).toArray();
        classes = Arrays.stream(etiquettes).distinct().sorted().toArray();
        int nc = classes.length;
        int d = x[0].length;
        moyenne = new double[nc][d];
        variance = new double[nc][d];
        int[] effectif = new int[nc];

        // 1) Moyennes μ_ij de chaque classe.
        for (int n = 0; n < x.length; n++) {
            int c = Arrays.binarySearch(classes, etiquettes[n]);
            effectif[c]++;
            for (int j = 0; j < d; j++) {
                moyenne[c][j] += x[n][j];
            }
        }
        for (int c = 0; c < nc; c++) {
            for (int j = 0; j < d; j++) {
                moyenne[c][j] /= effectif[c];
            }
        }
        // 2) Variances σ²_ij de chaque classe.
        for (int n = 0; n < x.length; n++) {
            int c = Arrays.binarySearch(classes, etiquettes[n]);
            for (int j = 0; j < d; j++) {
                double e = x[n][j] - moyenne[c][j];
                variance[c][j] += e * e;
            }
        }
        for (int c = 0; c < nc; c++) {
            for (int j = 0; j < d; j++) {
                variance[c][j] /= effectif[c];
            }
        }
        // 3) Variante « variance commune » : moyenne des variances des classes.
        if (varianceCommune) {
            for (int j = 0; j < d; j++) {
                double s = 0;
                for (int c = 0; c < nc; c++) {
                    s += variance[c][j];
                }
                for (int c = 0; c < nc; c++) {
                    variance[c][j] = s / nc;
                }
            }
        }
        for (int c = 0; c < nc; c++) {
            for (int j = 0; j < d; j++) {
                variance[c][j] = Math.max(variance[c][j], VARIANCE_MIN);
            }
        }
        // 4) Probabilités a priori P(ω_i) estimées par les fréquences d'apprentissage.
        logPrior = new double[nc];
        for (int c = 0; c < nc; c++) {
            logPrior[c] = Math.log((double) effectif[c] / x.length);
        }
    }

    /** Fonction discriminante g_i(x) = ln p(x | ω_i) + ln P(ω_i). */
    private double discriminante(int c, double[] x) {
        double g = logPrior[c];
        for (int j = 0; j < x.length; j++) {
            double e = x[j] - moyenne[c][j];
            g -= 0.5 * (Math.log(2 * Math.PI * variance[c][j]) + e * e / variance[c][j]);
        }
        return g;
    }

    @Override
    public Prediction predire(Echantillon echantillon) {
        if (normaliseur == null) {
            throw new IllegalStateException("Classifieur non entraine");
        }
        double[] x = normaliseur.appliquer(echantillon.vecteur(methode));
        int nc = classes.length;
        double[] g = new double[nc];
        int meilleure = 0;
        for (int c = 0; c < nc; c++) {
            g[c] = discriminante(c, x);
            if (g[c] > g[meilleure]) {
                meilleure = c;
            }
        }
        // Probabilités a posteriori P(ω_i | x) = exp(g_i) / Σ exp(g_k) (scores de confiance).
        double[] s = new double[nc];
        double total = 0;
        for (int c = 0; c < nc; c++) {
            s[c] = Math.exp(g[c] - g[meilleure]);
            total += s[c];
        }
        for (int c = 0; c < nc; c++) {
            s[c] /= total;
        }
        return new Prediction(classes[meilleure], classes.clone(), s, 1.0 - s[meilleure]);
    }

    @Override
    public String nom() {
        return "Bayes[" + methode + (varianceCommune ? ",variance commune" : ",variance par classe") + "]";
    }
}
