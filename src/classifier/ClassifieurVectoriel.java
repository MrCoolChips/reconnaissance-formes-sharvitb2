package classifier;

import model.Echantillon;
import model.Methode;

import java.util.Arrays;
import java.util.List;

/**
 * Base commune des classifieurs « appris » de l'approche 2.d (SVM, MLP).
 *
 * <p>Elle prend en charge :</p>
 * <ul>
 *   <li>l'extraction du vecteur caractéristique : une méthode M ou la concaténation de
 *       plusieurs méthodes (ex. les cinq descripteurs, notée CONCAT) ;</li>
 *   <li>la normalisation z-score, <b>toujours estimée sur l'apprentissage seul</b> : SVM à
 *       noyau RBF et MLP sont sensibles à l'échelle des composantes (les moments de Zernike
 *       vont jusqu'à 10⁴ alors que ART est dans [0, 1]) ;</li>
 *   <li>la correspondance étiquette de classe ↔ indice 0..C−1.</li>
 * </ul>
 */
public abstract class ClassifieurVectoriel implements Classifieur {

    /** Méthodes concaténées pour former le vecteur d'entrée. */
    protected final Methode[] methodes;

    private Normaliseur normaliseur;
    /** Étiquettes des classes présentes dans l'apprentissage (triées). */
    protected int[] classes;

    /**
     * @param methodes méthodes de description utilisées (une seule, ou plusieurs concaténées)
     */
    protected ClassifieurVectoriel(Methode... methodes) {
        if (methodes.length == 0) {
            throw new IllegalArgumentException("Au moins une methode est necessaire");
        }
        this.methodes = methodes.clone();
    }

    @Override
    public final void entrainer(List<Echantillon> apprentissage) {
        List<double[]> brut = apprentissage.stream().map(this::extraire).toList();
        normaliseur = Normaliseur.ajuster(TypeNormalisation.ZSCORE, brut);
        double[][] x = brut.stream().map(normaliseur::appliquer).toArray(double[][]::new);
        classes = apprentissage.stream().mapToInt(Echantillon::classe).distinct().sorted().toArray();
        int[] y = apprentissage.stream().mapToInt(e -> Arrays.binarySearch(classes, e.classe())).toArray();
        apprendre(x, y, classes.length);
    }

    @Override
    public final Prediction predire(Echantillon e) {
        if (normaliseur == null) {
            throw new IllegalStateException("Classifieur non entraine");
        }
        double[] s = scores(normaliseur.appliquer(extraire(e)));
        int best = 0;
        for (int c = 1; c < s.length; c++) {
            if (s[c] > s[best]) {
                best = c;
            }
        }
        // « proximite » : 1 − confiance de la classe retenue (faible = décision sûre).
        return new Prediction(classes[best], classes.clone(), s, 1.0 - s[best]);
    }

    /**
     * Apprentissage sur des données déjà normalisées.
     *
     * @param x  vecteurs d'apprentissage normalisés (n × d)
     * @param y  indices de classe 0..nbClasses−1
     * @param nbClasses nombre de classes C
     */
    protected abstract void apprendre(double[][] x, int[] y, int nbClasses);

    /**
     * Scores de confiance d'un vecteur normalisé : positifs, de somme 1, la classe retenue
     * étant celle de score maximal.
     *
     * @param x vecteur normalisé
     * @return un score par indice de classe
     */
    protected abstract double[] scores(double[] x);

    /** Vecteur brut (concaténation des méthodes demandées). */
    private double[] extraire(Echantillon e) {
        return methodes.length == 1 ? e.vecteur(methodes[0]) : e.concatenation(methodes);
    }

    /** @return le nom de la représentation : « ART », … ou « CONCAT ». */
    protected String nomRepresentation() {
        return methodes.length == 1 ? methodes[0].name()
                : methodes.length == Methode.values().length ? "CONCAT" : Arrays.toString(methodes);
    }
}
