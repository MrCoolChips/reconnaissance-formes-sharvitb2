package classifier;

import model.Echantillon;
import model.Methode;

import java.util.List;
import java.util.Map;
import java.util.TreeMap;

/**
 * Extension : k-PPV dont k est choisi <b>automatiquement</b> à chaque apprentissage.
 *
 * <p>Pour chaque k candidat, le taux de reconnaissance est estimé par leave-one-out
 * interne sur l'ensemble d'apprentissage seul ; on garde le meilleur k (le plus petit en
 * cas d'égalité). L'échantillon de test n'intervient jamais dans le choix : c'est une
 * validation imbriquée, qui supprime le biais optimiste d'un k choisi sur le test.</p>
 */
public final class KnnAuto implements Classifieur {

    /** Valeurs de k essayées. */
    public static final int[] K_CANDIDATS = {1, 3, 5, 7, 9};

    private final Methode methode;
    private final ConfigKnn base;
    /** Statistique partagée entre les plis : k → nombre de fois où il a été choisi. */
    private final Map<Integer, Integer> kChoisis;

    private KPlusProchesVoisins courant;

    /**
     * @param methode  méthode de description
     * @param base     distance, normalisation et règle d'égalité (k est remplacé)
     * @param kChoisis compteur (partagé) des k retenus, ou null
     */
    public KnnAuto(Methode methode, ConfigKnn base, Map<Integer, Integer> kChoisis) {
        this.methode = methode;
        this.base = base;
        this.kChoisis = kChoisis;
    }

    @Override
    public void entrainer(List<Echantillon> apprentissage) {
        KPlusProchesVoisins meilleur = null;
        double meilleurTaux = -1;
        for (int k : K_CANDIDATS) {
            KPlusProchesVoisins essai = new ConfigKnn(k, base.distance(), base.normalisation(), base.regle())
                    .creer(methode);
            essai.entrainer(apprentissage);
            double t = essai.tauxLeaveOneOutInterne();
            if (t > meilleurTaux) {          // « > » strict : le plus petit k gagne les égalités
                meilleurTaux = t;
                meilleur = essai;
            }
        }
        courant = meilleur;
        if (kChoisis != null) {
            synchronized (kChoisis) {
                kChoisis.merge(courant.config().k(), 1, Integer::sum);
            }
        }
    }

    @Override
    public Prediction predire(Echantillon x) {
        if (courant == null) {
            throw new IllegalStateException("Classifieur non entraine");
        }
        return courant.predire(x);
    }

    /** @return un nouveau compteur vide pour {@code kChoisis}. */
    public static Map<Integer, Integer> nouveauCompteur() {
        return new TreeMap<>();
    }

    @Override
    public String nom() {
        return "kPPV-auto[" + methode + "," + base.distance().nom() + "," + base.normalisation() + "]";
    }
}
