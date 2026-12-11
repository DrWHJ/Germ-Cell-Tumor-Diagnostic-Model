import argparse
import csv

from gct_pipeline.data.cases import SEQ


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("output")
    a = p.parse_args()
    with open(a.output, "x", newline="", encoding="utf-8") as f:
        csv.writer(f).writerow(
            [
                "id",
                "cohort",
                "diagnosis",
                *SEQ,
                "manual",
                "scanner",
                "age",
                "sex",
                "location",
                "afp",
                "afp_uln",
                "hcg",
                "hcg_uln",
            ]
        )
