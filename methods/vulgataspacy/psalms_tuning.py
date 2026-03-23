import vulgata_psalms
print("Importing module:", vulgata_psalms.__file__)

import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from vulgata_psalms import analyze_and_compare_psalms_multi_threshold
from typing import List, Dict, Tuple, Optional


def tune_psalms_distance_two_columns_fast(
    csv_file: str,
    text_columns=("Text", "Full_text"),
    distances=(0.20, 0.30, 0.40, 0.50, 0.60, 0.70),
    delimiter: str = ",",
    ref_book_column: str = "REF_book",
    ref_chapter_column: str = "REF_chapter",
    ref_verse_column: str = "REF_verse",
    paragraph_id_column: str = "paragraph_id",
    style: str = "sent",
    save_results: bool = True,
    output_dir: str = "psalms_tuning_two_columns_fast",
    force_rebuild: bool = False,
    psalm_csv_file: Optional[str] = None,
):
    os.makedirs(output_dir, exist_ok=True)

    comparison_rows = []
    all_results = {}

    for text_column in text_columns:
        print("\n" + "#" * 80)
        print(f"PROCESSING COLUMN: {text_column}")
        print("#" * 80)

        results_by_distance = analyze_and_compare_psalms_multi_threshold(
            csv_filepath=csv_file,
            max_distances=distances,
            style=style,
            delimiter=delimiter,
            text_column=text_column,
            ref_book_column=ref_book_column,
            ref_chapter_column=ref_chapter_column,
            ref_verse_column=ref_verse_column,
            paragraph_id_column=paragraph_id_column,
            verbose=False,
            force_rebuild=force_rebuild,
            psalm_csv_file=psalm_csv_file,
        )

        all_results[text_column] = results_by_distance

        for dist, results in results_by_distance.items():
            total = len(results)
            status_counts = results["Status"].value_counts()

            correct = status_counts.get("Correct", 0)
            partial = status_counts.get("Partial", 0)
            not_identified = status_counts.get("Not identified", 0)

            multiple_generic = status_counts.get("Multiple options", 0)
            multiple_correct = status_counts.get("Multiple (including correct one)", 0)
            multiple_wrong = status_counts.get("Multiple (only wrong)", 0)

            wrong_book = status_counts.get("Wrong book", 0)
            wrong_chapter = status_counts.get("Wrong chapter", 0)
            wrong_verse = status_counts.get("Wrong verse", 0)
            invalid = status_counts.get("Invalid", 0)
            new = status_counts.get("New", 0)

            fuzzy_correct = correct + multiple_correct
            recognized = total - not_identified

            accuracy = correct / total * 100
            precision = correct / (recognized + 1e-10)
            recall = correct / total
            f1 = 2 * precision * recall / (precision + recall + 1e-10)

            fuzzy_precision = fuzzy_correct / (recognized + 1e-10)
            fuzzy_recall = fuzzy_correct / total
            fuzzy_f1 = 2 * fuzzy_precision * fuzzy_recall / (fuzzy_precision + fuzzy_recall + 1e-10)

            comparison_rows.append({
                "text_column": text_column,
                "max_distance": dist,
                "total": total,
                "correct": correct,
                "partial": partial,
                "multiple_correct": multiple_correct,
                "multiple_wrong": multiple_wrong,
                "multiple_generic": multiple_generic,
                "wrong_book": wrong_book,
                "wrong_chapter": wrong_chapter,
                "wrong_verse": wrong_verse,
                "invalid": invalid,
                "new": new,
                "not_identified": not_identified,
                "recognized": recognized,
                "fuzzy_correct": fuzzy_correct,
                "accuracy": accuracy,
                "precision": precision * 100,
                "recall": recall * 100,
                "f1": f1 * 100,
                "fuzzy_precision": fuzzy_precision * 100,
                "fuzzy_recall": fuzzy_recall * 100,
                "fuzzy_f1": fuzzy_f1 * 100,
            })

            if save_results:
                safe_col = text_column.lower().replace(" ", "_")
                out_file = os.path.join(output_dir, f"psalms_results_{safe_col}_{dist:.2f}.csv")
                results.to_csv(out_file, index=False)

    comparison_df = pd.DataFrame(comparison_rows)

    if save_results and not comparison_df.empty:
        comparison_df.to_csv(os.path.join(output_dir, "comparison_summary.csv"), index=False)

    return comparison_df, all_results