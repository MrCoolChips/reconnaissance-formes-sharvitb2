package io;

import javax.imageio.ImageIO;
import java.awt.image.BufferedImage;
import java.io.ByteArrayOutputStream;
import java.io.IOException;
import java.io.UncheckedIOException;
import java.nio.charset.StandardCharsets;
import java.nio.file.Files;
import java.nio.file.Path;
import java.time.LocalDateTime;
import java.time.format.DateTimeFormatter;
import java.util.Base64;
import java.util.Locale;
import java.util.Map;
import java.util.TreeMap;
import java.util.regex.Matcher;
import java.util.regex.Pattern;
import java.util.stream.Stream;

/**
 * Génère le tableau de bord de visualisation {@code results/tableau_de_bord.html}.
 *
 * <p>Le modèle HTML ({@code ui/modele_tableau_de_bord.html}) contient tout le rendu (graphiques
 * SVG en JavaScript, sans bibliothèque). Cette classe y injecte, à la place du marqueur
 * {@code /*__DONNEES__*&#47;null}, un objet JSON :</p>
 * <pre>
 *   { "genere": "date", "csv": { "knn_grille_6classes": "contenu…", … },
 *     "images": { "S01N001": "data:image/png;base64,…", … } }
 * </pre>
 * <p>Les fichiers CSV sont ceux du dossier de résultats ; les vignettes sont les images PGM de
 * la base, converties en PNG. Le fichier produit est autonome : il s'ouvre dans n'importe quel
 * navigateur, hors ligne. Une interface n'est pas exigée par le sujet : ce tableau de bord
 * sert à illustrer le dossier d'analyse et la présentation.</p>
 */
public final class TableauDeBord {

    /** Marqueur remplacé par les données dans le modèle. */
    static final String MARQUEUR = "/*__DONNEES__*/null";
    /** Nom du fichier produit dans le dossier de résultats. */
    public static final String NOM_FICHIER = "tableau_de_bord.html";

    private static final Pattern NOM_PGM = Pattern.compile("s(\\d+)n(\\d+)\\.pgm", Pattern.CASE_INSENSITIVE);

    private TableauDeBord() {
    }

    /**
     * Génère le tableau de bord.
     *
     * @param modele    chemin du modèle HTML
     * @param resultats dossier contenant les CSV (le HTML y est écrit)
     * @param images    dossier des images PGM (peut être {@code null} ou absent : pas de vignettes)
     * @return le chemin du fichier HTML écrit
     * @throws IOException si le modèle ou un fichier de résultats ne peut pas être lu
     */
    public static Path generer(Path modele, Path resultats, Path images) throws IOException {
        String html = Files.readString(modele, StandardCharsets.UTF_8);
        if (!html.contains(MARQUEUR)) {
            throw new IOException("Marqueur " + MARQUEUR + " absent du modele " + modele);
        }
        Map<String, String> csv = new TreeMap<>();
        try (Stream<Path> s = Files.list(resultats)) {
            for (Path p : s.filter(f -> f.getFileName().toString().endsWith(".csv")).sorted().toList()) {
                String nom = p.getFileName().toString();
                csv.put(nom.substring(0, nom.length() - 4), Files.readString(p, StandardCharsets.UTF_8));
            }
        }
        Map<String, String> vignettes = new TreeMap<>();
        if (images != null && Files.isDirectory(images)) {
            try (Stream<Path> s = Files.list(images)) {
                for (Path p : s.sorted().toList()) {
                    Matcher m = NOM_PGM.matcher(p.getFileName().toString());
                    if (m.matches()) {
                        String id = String.format("S%02dN%03d", Integer.parseInt(m.group(1)), Integer.parseInt(m.group(2)));
                        vignettes.put(id, "data:image/png;base64," + enPng(lirePgm(p)));
                    }
                }
            }
        }

        StringBuilder json = new StringBuilder("{\"genere\":")
                .append(chaine(LocalDateTime.now().format(DateTimeFormatter.ofPattern("dd/MM/yyyy HH:mm", Locale.ROOT))))
                .append(",\"csv\":");
        objet(json, csv);
        json.append(",\"images\":");
        objet(json, vignettes);
        json.append('}');

        Path sortie = resultats.resolve(NOM_FICHIER);
        Files.writeString(sortie, html.replace(MARQUEUR, json.toString()), StandardCharsets.UTF_8);
        return sortie;
    }

    /**
     * Lit une image PGM (formats P5 binaire et P2 texte, niveaux de gris sur 8 bits).
     *
     * @param p chemin du fichier
     * @return l'image en niveaux de gris
     * @throws IOException si le fichier est illisible ou dans un format non géré
     */
    static BufferedImage lirePgm(Path p) throws IOException {
        byte[] b = Files.readAllBytes(p);
        int[] pos = {0};
        String magique = jeton(b, pos);
        if (!magique.equals("P5") && !magique.equals("P2")) {
            throw new IOException("Format PGM non gere (" + magique + ") : " + p);
        }
        int w = Integer.parseInt(jeton(b, pos));
        int h = Integer.parseInt(jeton(b, pos));
        int max = Integer.parseInt(jeton(b, pos));
        BufferedImage img = new BufferedImage(w, h, BufferedImage.TYPE_BYTE_GRAY);
        if (magique.equals("P5")) {
            int debut = pos[0] + 1; // un seul blanc sépare l'en-tête des données
            int octets = max < 256 ? 1 : 2;
            for (int i = 0; i < w * h; i++) {
                int k = debut + i * octets;
                int v = k < b.length ? b[k] & 0xff : 255;
                if (octets == 2 && k + 1 < b.length) {
                    v = ((b[k] & 0xff) << 8 | (b[k + 1] & 0xff));
                }
                img.getRaster().setSample(i % w, i / w, 0, v * 255 / max);
            }
        } else {
            for (int i = 0; i < w * h; i++) {
                img.getRaster().setSample(i % w, i / w, 0, Integer.parseInt(jeton(b, pos)) * 255 / max);
            }
        }
        return img;
    }

    /** Lit le prochain jeton ASCII de l'en-tête PGM (en ignorant blancs et commentaires #). */
    private static String jeton(byte[] b, int[] pos) {
        int i = pos[0];
        while (i < b.length) {
            if (b[i] == '#') {
                while (i < b.length && b[i] != '\n') {
                    i++;
                }
            } else if (Character.isWhitespace(b[i])) {
                i++;
            } else {
                break;
            }
        }
        int debut = i;
        while (i < b.length && !Character.isWhitespace(b[i])) {
            i++;
        }
        pos[0] = i;
        return new String(b, debut, i - debut, StandardCharsets.US_ASCII);
    }

    private static String enPng(BufferedImage img) {
        try {
            ByteArrayOutputStream out = new ByteArrayOutputStream();
            ImageIO.write(img, "png", out);
            return Base64.getEncoder().encodeToString(out.toByteArray());
        } catch (IOException e) {
            throw new UncheckedIOException(e);
        }
    }

    private static void objet(StringBuilder sb, Map<String, String> m) {
        sb.append('{');
        boolean premier = true;
        for (Map.Entry<String, String> e : m.entrySet()) {
            if (!premier) {
                sb.append(',');
            }
            premier = false;
            sb.append(chaine(e.getKey())).append(':').append(chaine(e.getValue()));
        }
        sb.append('}');
    }

    /** Chaîne JSON échappée ; « &lt;/ » est échappé pour ne pas fermer la balise script. */
    private static String chaine(String s) {
        StringBuilder sb = new StringBuilder("\"");
        for (int i = 0; i < s.length(); i++) {
            char c = s.charAt(i);
            switch (c) {
                case '"' -> sb.append("\\\"");
                case '\\' -> sb.append("\\\\");
                case '\n' -> sb.append("\\n");
                case '\r' -> sb.append("\\r");
                case '\t' -> sb.append("\\t");
                case '/' -> sb.append(i > 0 && s.charAt(i - 1) == '<' ? "\\/" : "/");
                default -> {
                    if (c < 0x20 || c == ' ' || c == ' ') {
                        sb.append(String.format("\\u%04x", (int) c));
                    } else {
                        sb.append(c);
                    }
                }
            }
        }
        return sb.append('"').toString();
    }
}
