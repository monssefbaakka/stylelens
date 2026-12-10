-- Search constraints used before vector ranking.
CREATE INDEX products_article_type_gender_idx ON products (article_type, gender);
CREATE INDEX products_colour_normalized_idx ON products (lower(btrim(base_colour)));
