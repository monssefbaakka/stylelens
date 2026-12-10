package com.stylelens.catalog.search;

import com.stylelens.catalog.search.SearchExceptions.BadRequestException;

public record SearchFilters(String category, String colour, String articleType, String gender) {
    public SearchFilters {
        category = clean(category);
        colour = clean(colour);
        articleType = clean(articleType);
        gender = clean(gender);
        if (colour != null && !colour.equals("auto") && !ColourFamilies.names().contains(colour)) {
            throw new BadRequestException("Famille de couleur inconnue");
        }
    }

    private static String clean(String value) {
        if (value == null || value.isBlank()) return null;
        String result = value.trim();
        if (result.length() > 100) throw new BadRequestException("Filtre trop long");
        return result;
    }
}
