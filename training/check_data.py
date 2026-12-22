import os
import psycopg

def check_data():
    with psycopg.connect(
        host=os.getenv("POSTGRES_HOST", "db"),
        port=5432,
        dbname=os.environ["POSTGRES_DB"],
        user=os.environ["POSTGRES_USER"],
        password=os.environ["POSTGRES_PASSWORD"],
    ) as conn:
        with conn.cursor() as cur:
            cur.execute("""
                SELECT
                    COUNT(*),
                    COUNT(*) FILTER (
                        WHERE price IS NULL OR price <= 0
                    )
                FROM cars
            """)

            total, invalid = cur.fetchone()

    print(f"Total rows: {total}")
    print(f"Invalid prices: {invalid}")

    if total < 1000:
        raise ValueError("Dataset contains fewer than 1000 rows")

    if invalid > 0:
        raise ValueError("Dataset contains invalid prices")

    print("Data quality check passed")

if __name__ == "__main__":
    check_data()