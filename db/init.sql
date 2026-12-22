CREATE TABLE cars (
    id BIGSERIAL PRIMARY KEY,
    brand VARCHAR(100) NOT NULL,
    year SMALLINT NOT NULL,
    km_driven INTEGER NOT NULL CHECK (km_driven >= 0),
    fuel VARCHAR(50) NOT NULL,
    transmission VARCHAR(50) NOT NULL,
    price NUMERIC(12, 2) NOT NULL CHECK (price > 0)
);

COPY cars (
    brand,
    year,
    km_driven,
    fuel,
    transmission,
    price
)
FROM '/data/cars.csv'
WITH (FORMAT CSV, HEADER TRUE);
