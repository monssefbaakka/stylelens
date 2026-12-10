package com.stylelens.catalog.search;

import java.util.List;
import java.util.Locale;
import java.util.Map;
import java.util.Set;

/** Catalogue labels for each colour family. No fuzzy fallbacks when a filter is active. */
public final class ColourFamilies {
    private static final Map<String, List<String>> LABELS = Map.ofEntries(
            Map.entry("black", List.of("black", "charcoal")),
            Map.entry("white", List.of("white", "off white")),
            Map.entry("grey", List.of("grey", "silver", "steel", "grey melange")),
            Map.entry("blue", List.of("blue", "navy blue", "light blue", "turquoise blue", "teal")),
            Map.entry("green", List.of("green", "olive", "sea green", "lime green", "forest green", "fluorescent green")),
            Map.entry("red", List.of("red", "maroon", "burgundy")),
            Map.entry("pink", List.of("pink", "magenta", "rose")),
            Map.entry("purple", List.of("purple", "lavender", "mauve")),
            Map.entry("brown", List.of("brown", "coffee brown", "bronze")),
            Map.entry("beige", List.of("beige", "tan", "cream", "khaki", "nude")),
            Map.entry("yellow", List.of("yellow", "mustard", "gold", "golden")),
            Map.entry("orange", List.of("orange", "peach", "coral", "rust")),
            Map.entry("multi", List.of("multi", "multicolor", "multicolour")));
    private ColourFamilies() {}
    public static Set<String> names() { return LABELS.keySet(); }
    public static List<String> labels(String family) { return LABELS.getOrDefault(family, List.of()); }
    public static String ofLabel(String label) {
        if (label == null || label.isBlank()) return null;
        String value = label.trim().toLowerCase(Locale.ROOT);
        if ("charcoal".equals(value)) return "black";
        return LABELS.entrySet().stream().filter(e -> e.getValue().contains(value))
                .map(Map.Entry::getKey).findFirst().orElse(null);
    }
}
