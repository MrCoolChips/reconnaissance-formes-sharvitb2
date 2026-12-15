package classifier;

import model.Methode;

import java.util.Locale;
import java.util.Random;

/**
 * Perceptron multicouche (MLP) — approche 2.d (facultative), sans bibliothèque externe.
 *
 * <p><b>Architecture</b> : entrée x ∈ R^d (z-score), une couche cachée de H neurones à
 * activation tanh, une couche de sortie softmax à C neurones :</p>
 * <pre>
 *   h = tanh(W₁ x + b₁)          z = W₂ h + b₂          p_c = exp(z_c) / Σ_k exp(z_k)
 * </pre>
 * <p><b>Apprentissage</b> : minimisation de l'entropie croisée régularisée</p>
 * <pre>
 *   L = −(1/n) Σ_i log p_{y_i}(x_i) + (λ/2) (||W₁||² + ||W₂||²)
 * </pre>
 * <p>par rétropropagation du gradient (∂L/∂z = p − onehot(y), ∂L/∂h = W₂ᵀ ∂L/∂z,
 * ∂L/∂a = ∂L/∂h ⊙ (1 − h²)) et descente de gradient stochastique par mini-lots avec
 * l'optimiseur Adam (Kingma &amp; Ba, 2015). Les poids sont initialisés selon Xavier/Glorot
 * (U[−√(6/(fan_in+fan_out)), +√(6/(fan_in+fan_out))]). La graine est fixée : les résultats
 * sont reproductibles.</p>
 *
 * <p>Le score de confiance d'une classe est directement la probabilité a posteriori p_c.</p>
 */
public final class Mlp extends ClassifieurVectoriel {

    private static final double BETA1 = 0.9;
    private static final double BETA2 = 0.999;
    private static final double EPS_ADAM = 1e-8;
    private static final int TAILLE_LOT = 16;

    private final int nbCaches;
    private final double lambda;
    private final int epoques;
    private final double pas;
    private final long graine;

    private double[][] w1;
    private double[] b1;
    private double[][] w2;
    private double[] b2;

    /**
     * @param nbCaches nombre H de neurones cachés
     * @param lambda   coefficient λ de régularisation L2 (« weight decay »)
     * @param epoques  nombre de passages sur l'ensemble d'apprentissage
     * @param pas      pas d'apprentissage d'Adam
     * @param graine   graine aléatoire (initialisation et ordre des mini-lots)
     * @param methodes représentation (une méthode ou plusieurs concaténées)
     */
    public Mlp(int nbCaches, double lambda, int epoques, double pas, long graine, Methode... methodes) {
        super(methodes);
        if (nbCaches < 1 || epoques < 1 || lambda < 0 || pas <= 0) {
            throw new IllegalArgumentException("Parametres MLP invalides");
        }
        this.nbCaches = nbCaches;
        this.lambda = lambda;
        this.epoques = epoques;
        this.pas = pas;
        this.graine = graine;
    }

    @Override
    protected void apprendre(double[][] x, int[] y, int nbClasses) {
        int n = x.length;
        int d = x[0].length;
        int h = nbCaches;
        int c = nbClasses;
        Random alea = new Random(graine);
        w1 = xavier(h, d, alea);
        b1 = new double[h];
        w2 = xavier(c, h, alea);
        b2 = new double[c];

        // Moments d'Adam (premier m, second v) pour chaque paramètre.
        double[][] mW1 = new double[h][d], vW1 = new double[h][d];
        double[] mB1 = new double[h], vB1 = new double[h];
        double[][] mW2 = new double[c][h], vW2 = new double[c][h];
        double[] mB2 = new double[c], vB2 = new double[c];
        // Gradients accumulés sur un mini-lot.
        double[][] gW1 = new double[h][d];
        double[] gB1 = new double[h];
        double[][] gW2 = new double[c][h];
        double[] gB2 = new double[c];

        double[] cache = new double[h];
        double[] sortie = new double[c];
        double[] dCache = new double[h];
        int[] ordre = new int[n];
        for (int i = 0; i < n; i++) {
            ordre[i] = i;
        }
        int t = 0;
        for (int ep = 0; ep < epoques; ep++) {
            melanger(ordre, alea);
            for (int debut = 0; debut < n; debut += TAILLE_LOT) {
                int fin = Math.min(n, debut + TAILLE_LOT);
                int taille = fin - debut;
                zero(gW1);
                java.util.Arrays.fill(gB1, 0);
                zero(gW2);
                java.util.Arrays.fill(gB2, 0);
                for (int r = debut; r < fin; r++) {
                    int i = ordre[r];
                    propager(x[i], cache, sortie);
                    // ∂L/∂z = p − onehot(y)
                    sortie[y[i]] -= 1.0;
                    java.util.Arrays.fill(dCache, 0);
                    for (int k = 0; k < c; k++) {
                        double dz = sortie[k];
                        gB2[k] += dz;
                        for (int j = 0; j < h; j++) {
                            gW2[k][j] += dz * cache[j];
                            dCache[j] += w2[k][j] * dz;
                        }
                    }
                    for (int j = 0; j < h; j++) {
                        double da = dCache[j] * (1 - cache[j] * cache[j]); // tanh' = 1 − h²
                        gB1[j] += da;
                        double[] g = gW1[j];
                        double[] xi = x[i];
                        for (int q = 0; q < d; q++) {
                            g[q] += da * xi[q];
                        }
                    }
                }
                // Moyenne sur le lot + régularisation L2 (sur les poids, pas sur les biais).
                t++;
                double inv = 1.0 / taille;
                double corr1 = 1 - Math.pow(BETA1, t);
                double corr2 = 1 - Math.pow(BETA2, t);
                adam(w1, gW1, mW1, vW1, inv, corr1, corr2, true);
                adam(w2, gW2, mW2, vW2, inv, corr1, corr2, true);
                adam(new double[][]{b1}, new double[][]{gB1}, new double[][]{mB1}, new double[][]{vB1},
                        inv, corr1, corr2, false);
                adam(new double[][]{b2}, new double[][]{gB2}, new double[][]{mB2}, new double[][]{vB2},
                        inv, corr1, corr2, false);
            }
        }
    }

    /** Une mise à jour Adam : θ ← θ − η m̂ / (√v̂ + ε). */
    private void adam(double[][] p, double[][] g, double[][] m, double[][] v, double inv,
                      double corr1, double corr2, boolean regulariser) {
        for (int a = 0; a < p.length; a++) {
            for (int b = 0; b < p[a].length; b++) {
                double grad = g[a][b] * inv + (regulariser ? lambda * p[a][b] : 0);
                m[a][b] = BETA1 * m[a][b] + (1 - BETA1) * grad;
                v[a][b] = BETA2 * v[a][b] + (1 - BETA2) * grad * grad;
                p[a][b] -= pas * (m[a][b] / corr1) / (Math.sqrt(v[a][b] / corr2) + EPS_ADAM);
            }
        }
    }

    /** Propagation avant : remplit h (couche cachée) et p (probabilités softmax). */
    private void propager(double[] x, double[] h, double[] p) {
        for (int j = 0; j < h.length; j++) {
            double a = b1[j];
            double[] w = w1[j];
            for (int q = 0; q < x.length; q++) {
                a += w[q] * x[q];
            }
            h[j] = Math.tanh(a);
        }
        double max = Double.NEGATIVE_INFINITY;
        for (int k = 0; k < p.length; k++) {
            double z = b2[k];
            for (int j = 0; j < h.length; j++) {
                z += w2[k][j] * h[j];
            }
            p[k] = z;
            max = Math.max(max, z);
        }
        double s = 0;
        for (int k = 0; k < p.length; k++) {
            p[k] = Math.exp(p[k] - max); // soustraction du max : stabilité numérique
            s += p[k];
        }
        for (int k = 0; k < p.length; k++) {
            p[k] /= s;
        }
    }

    @Override
    protected double[] scores(double[] x) {
        double[] p = new double[b2.length];
        propager(x, new double[nbCaches], p);
        return p;
    }

    private static double[][] xavier(int lignes, int colonnes, Random alea) {
        double borne = Math.sqrt(6.0 / (lignes + colonnes));
        double[][] w = new double[lignes][colonnes];
        for (double[] l : w) {
            for (int j = 0; j < colonnes; j++) {
                l[j] = (2 * alea.nextDouble() - 1) * borne;
            }
        }
        return w;
    }

    private static void melanger(int[] t, Random alea) {
        for (int i = t.length - 1; i > 0; i--) {
            int j = alea.nextInt(i + 1);
            int v = t[i];
            t[i] = t[j];
            t[j] = v;
        }
    }

    private static void zero(double[][] m) {
        for (double[] l : m) {
            java.util.Arrays.fill(l, 0);
        }
    }

    /** @return une description courte des hyperparamètres, ex. « H=32,l=1e-3,ep=150 ». */
    public String description() {
        return String.format(Locale.ROOT, "H=%d,l=%.0e,ep=%d", nbCaches, lambda, epoques);
    }

    @Override
    public String nom() {
        return "MLP[" + nomRepresentation() + "," + description() + "]";
    }
}
