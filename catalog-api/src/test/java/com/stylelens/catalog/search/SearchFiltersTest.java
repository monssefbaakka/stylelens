package com.stylelens.catalog.search;

import org.junit.jupiter.api.Test;
import java.util.HashSet;
import static org.junit.jupiter.api.Assertions.*;

class SearchFiltersTest {
    @Test
    void trimsFiltersAndTreatsWhitespaceAsUnset() {
        var filters = new SearchFilters(" Footwear ", " auto ", " ", " Women ");
        assertEquals("Footwear", filters.category());
        assertEquals("auto", filters.colour());
        assertNull(filters.articleType());
        assertEquals("Women", filters.gender());
    }

    @Test
    void rejectsUnknownColourAndOversizedFilters() {
        assertThrows(SearchExceptions.BadRequestException.class,
                () -> new SearchFilters(null, "unknown", null, null));
        assertThrows(SearchExceptions.BadRequestException.class,
                () -> new SearchFilters(null, null, "x".repeat(101), null));
    }

    @Test
    void catalogueColourFamiliesAreDisjointAndStable() {
        var known = new HashSet<String>();
        for (String group : ColourFamilies.names()) {
            for (String label : ColourFamilies.labels(group)) {
                assertTrue(known.add(label), label);
                assertEquals(group, ColourFamilies.ofLabel(" " + label.toUpperCase(java.util.Locale.ROOT) + " "));
            }
        }
        assertNull(ColourFamilies.ofLabel("not in the catalogue"));
    }
}
