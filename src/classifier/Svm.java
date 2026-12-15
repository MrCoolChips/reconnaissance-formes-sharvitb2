package classifier;

import model.Methode;

import java.util.Locale;

/**
 * Séparateur à Vaste Marge (SVM) multi-classe — approche 2.d (facultative), sans
 * bibliothèque externe.
 *
 * <p><b>Problème binaire</b> (classes ±1). On résout le dual à marge souple :</p>
 * <pre>
 *   min_α  ½ αᵀQα − Σ α_i     avec  Q_ij = y_i y_j K(x_i, x_j),
 *   sous   0 ≤ α_i ≤ C   et   Σ y_i α_i = 0
 * </pre>
 * <p>par l'algorithme SMO (Sequential Minimal Optimization, Platt 1998) avec la sélection
 * de la paire la plus violante (« maximal violating pair », comme LIBSVM) : à chaque
 * itération on choisit</p>
 * <pre>
 *   i = argmax_{t ∈ I_up}  −y_t ∇_t        j = argmin_{t ∈ I_low} −y_t ∇_t
 * </pre>
 * <p>on optimise analytiquement (α_i, α_j) en restant dans la boîte [0, C]², puis on met à
 * jour le gradient ∇ = Qα − 1. On s'arrête quand l'écart m(α) − M(α) &lt; ε (conditions
 * KKT satisfaites à ε près). La fonction de décision est</p>
 * <pre>
 *   f(x) = Σ_i α_i y_i K(x_i, x) − ρ
 * </pre>
 *
 * <p><b>Noyaux</b> : linéaire K(a,b) = ⟨a,b⟩ ou gaussien (RBF) K(a,b) = exp(−γ ||a − b||²),
 * avec γ = facteur / d (d = dimension, données centrées-réduites).</p>
 *
 * <p><b>Multi-classe « un contre un »</b> : C(C−1)/2 SVM binaires, chacune apprise sur les
 * seuls échantillons des deux classes concernées. Chaque SVM vote pour une classe ; la
 * classe la plus votée l'emporte. Score de confiance continu (courbes P/R, départage des
 * égalités) :</p>
 * <pre>
 *   s_c = ( V_c + (1/2)·(1/(C−1))·Σ_{d≠c} σ(f_cd(x)) ) normalisé,   σ(u) = 1 / (1 + e^{−u})
 * </pre>
 * <p>le second terme, strictement inférieur à ½, ne peut pas inverser un écart d'un vote.</p>
 */
public final class Svm extends ClassifieurVectoriel {

    /** Type de noyau. */
    public enum Noyau {
        LINEAIRE, RBF
    }

    /** Tolérance sur les conditions KKT. */
    private static final double EPSILON = 1e-3;
    /** Garde-fou sur le nombre d'itérations SMO. */
    private static final int ITERATIONS_MAX = 100_000;
    /** Valeur minimale du coefficient quadratique (noyau non défini positif). */
    private static final double TAU = 1e-12;

    private final Noyau noyau;
    private final double cPenalite;
    private final double facteurGamma;

    private double gamma;
    private int nbClasses;
    /** Modèles binaires : modeles[a][b] pour a &lt; b (classe a ↔ +1, classe b ↔ −1). */
    private Binaire[][] modeles;

    /** Modèle binaire appris : vecteurs de support, coefficients α_i y_i et biais ρ. */
    private record Binaire(double[][] supports, double[] coef, double rho) {
    }

    /**
     * @param noyau        type de noyau
     * @param cPenalite    constante C de la marge souple (compromis marge / erreurs)
     * @param facteurGamma γ = facteurGamma / d pour le noyau RBF (ignoré en linéaire)
     * @param methodes     représentation (une méthode ou plusieurs concaténées)
     */
    public Svm(Noyau noyau, double cPenalite, double facteurGamma, Methode... methodes) {
        super(methodes);
        if (cPenalite <= 0 || facteurGamma <= 0) {
            throw new IllegalArgumentException("C et gamma doivent etre > 0");
        }
        this.noyau = noyau;
        this.cPenalite = cPenalite;
        this.facteurGamma = facteurGamma;
    }

    @Override
    protected void apprendre(double[][] x, int[] y, int nbClasses) {
        this.nbClasses = nbClasses;
        this.gamma = facteurGamma / x[0].length;
        modeles = new Binaire[nbClasses][nbClasses];
        for (int a = 0; a < nbClasses; a++) {
            for (int b = a + 1; b < nbClasses; b++) {
                // Sous-problème « a contre b ».
                int n = 0;
                for (int c : y) {
                    if (c == a || c == b) {
                        n++;
                    }
                }
                double[][] xs = new double[n][];
                int[] ys = new int[n];
                for (int i = 0, p = 0; i < y.length; i++) {
                    if (y[i] == a || y[i] == b) {
                        xs[p] = x[i];
                        ys[p++] = y[i] == a ? 1 : -1;
                    }
                }
                modeles[a][b] = smo(xs, ys);
            }
        }
    }

    /**
     * Résolution du dual SVM binaire par SMO.
     *
     * @param x vecteurs
     * @param y étiquettes ±1
     * @return le modèle binaire (seuls les α_i &gt; 0 sont conservés)
     */
    private Binaire smo(double[][] x, int[] y) {
        int n = x.length;
        double[][] k = new double[n][n];
        for (int i = 0; i < n; i++) {
            for (int j = i; j < n; j++) {
                k[i][j] = k[j][i] = noyau(x[i], x[j]);
            }
        }
        double[] alpha = new double[n];
        double[] g = new double[n];          // gradient ∇ = Qα − 1 (α = 0 au départ)
        java.util.Arrays.fill(g, -1.0);
        double c = cPenalite;

        for (int it = 0; it < ITERATIONS_MAX; it++) {
            // Sélection de la paire la plus violante.
            int i = -1;
            int j = -1;
            double gMax = Double.NEGATIVE_INFINITY;
            double gMin = Double.POSITIVE_INFINITY;
            for (int t = 0; t < n; t++) {
                double v = -y[t] * g[t];
                boolean up = (y[t] == 1 && alpha[t] < c) || (y[t] == -1 && alpha[t] > 0);
                boolean low = (y[t] == -1 && alpha[t] < c) || (y[t] == 1 && alpha[t] > 0);
                if (up && v > gMax) {
                    gMax = v;
                    i = t;
                }
                if (low && v < gMin) {
                    gMin = v;
                    j = t;
                }
            }
            if (i < 0 || j < 0 || gMax - gMin < EPSILON) {
                break; // conditions KKT vérifiées à ε près
            }

            double ai = alpha[i];
            double aj = alpha[j];
            double qij = y[i] * y[j] * k[i][j];
            // Optimisation analytique de (α_i, α_j) le long de la contrainte Σ y α = 0,
            // puis projection dans la boîte [0, C]² (même schéma que LIBSVM).
            if (y[i] != y[j]) {
                double quad = Math.max(k[i][i] + k[j][j] + 2 * qij, TAU);
                double delta = (-g[i] - g[j]) / quad;
                double diff = alpha[i] - alpha[j];
                alpha[i] += delta;
                alpha[j] += delta;
                if (diff > 0) {
                    if (alpha[j] < 0) {
                        alpha[j] = 0;
                        alpha[i] = diff;
                    }
                } else if (alpha[i] < 0) {
                    alpha[i] = 0;
                    alpha[j] = -diff;
                }
                if (diff > 0) {
                    if (alpha[i] > c) {
                        alpha[i] = c;
                        alpha[j] = c - diff;
                    }
                } else if (alpha[j] > c) {
                    alpha[j] = c;
                    alpha[i] = c + diff;
                }
            } else {
                double quad = Math.max(k[i][i] + k[j][j] - 2 * qij, TAU);
                double delta = (g[i] - g[j]) / quad;
                double somme = alpha[i] + alpha[j];
                alpha[i] -= delta;
                alpha[j] += delta;
                if (somme > c) {
                    if (alpha[i] > c) {
                        alpha[i] = c;
                        alpha[j] = somme - c;
                    }
                } else if (alpha[j] < 0) {
                    alpha[j] = 0;
                    alpha[i] = somme;
                }
                if (somme > c) {
                    if (alpha[j] > c) {
                        alpha[j] = c;
                        alpha[i] = somme - c;
                    }
                } else if (alpha[i] < 0) {
                    alpha[i] = 0;
                    alpha[j] = somme;
                }
            }
            // Mise à jour du gradient : ∇_t += Q_ti Δα_i + Q_tj Δα_j.
            double dai = alpha[i] - ai;
            double daj = alpha[j] - aj;
            for (int t = 0; t < n; t++) {
                g[t] += y[t] * (y[i] * k[t][i] * dai + y[j] * k[t][j] * daj);
            }
        }

        // Biais ρ : moyenne de y_t ∇_t sur les vecteurs libres (0 < α < C), sinon milieu
        // de l'intervalle admissible.
        double ub = Double.POSITIVE_INFINITY;
        double lb = Double.NEGATIVE_INFINITY;
        double sommeLibres = 0;
        int nbLibres = 0;
        for (int t = 0; t < n; t++) {
            double yg = y[t] * g[t];
            if (alpha[t] >= c) {
                if (y[t] == -1) {
                    ub = Math.min(ub, yg);
                } else {
                    lb = Math.max(lb, yg);
                }
            } else if (alpha[t] <= 0) {
                if (y[t] == 1) {
                    ub = Math.min(ub, yg);
                } else {
                    lb = Math.max(lb, yg);
                }
            } else {
                sommeLibres += yg;
                nbLibres++;
            }
        }
        double rho = nbLibres > 0 ? sommeLibres / nbLibres : (ub + lb) / 2;

        int nbSv = 0;
        for (double a : alpha) {
            if (a > 0) {
                nbSv++;
            }
        }
        double[][] sv = new double[nbSv][];
        double[] coef = new double[nbSv];
        for (int t = 0, p = 0; t < n; t++) {
            if (alpha[t] > 0) {
                sv[p] = x[t];
                coef[p++] = alpha[t] * y[t];
            }
        }
        return new Binaire(sv, coef, rho);
    }

    /** Valeur de la fonction de décision f(x) = Σ α_i y_i K(x_i, x) − ρ. */
    private double decision(Binaire m, double[] x) {
        double f = -m.rho();
        for (int i = 0; i < m.supports().length; i++) {
            f += m.coef()[i] * noyau(m.supports()[i], x);
        }
        return f;
    }

    @Override
    protected double[] scores(double[] x) {
        int nc = nbClasses;
        double[] votes = new double[nc];
        double[] sig = new double[nc];
        for (int a = 0; a < nc; a++) {
            for (int b = a + 1; b < nc; b++) {
                double f = decision(modeles[a][b], x);
                votes[f >= 0 ? a : b]++;
                double p = 1.0 / (1.0 + Math.exp(-f));
                sig[a] += p;
                sig[b] += 1 - p;
            }
        }
        double[] s = new double[nc];
        double total = 0;
        for (int c = 0; c < nc; c++) {
            s[c] = votes[c] + (nc > 1 ? 0.5 * sig[c] / (nc - 1) : 1);
            total += s[c];
        }
        for (int c = 0; c < nc; c++) {
            s[c] /= total;
        }
        return s;
    }

    private double noyau(double[] a, double[] b) {
        double s = 0;
        if (noyau == Noyau.LINEAIRE) {
            for (int j = 0; j < a.length; j++) {
                s += a[j] * b[j];
            }
            return s;
        }
        for (int j = 0; j < a.length; j++) {
            double e = a[j] - b[j];
            s += e * e;
        }
        return Math.exp(-gamma * s);
    }

    /** @return une description courte des hyperparamètres, ex. « RBF,C=10,g=1/d ». */
    public String description() {
        return noyau == Noyau.LINEAIRE
                ? String.format(Locale.ROOT, "LIN,C=%s", fmt(cPenalite))
                : String.format(Locale.ROOT, "RBF,C=%s,g=%s/d", fmt(cPenalite), fmt(facteurGamma));
    }

    private static String fmt(double v) {
        return v == Math.rint(v) ? Long.toString((long) v) : Double.toString(v);
    }

    @Override
    public String nom() {
        return "SVM[" + nomRepresentation() + "," + description() + "]";
    }
}
