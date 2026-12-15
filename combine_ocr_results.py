"""
Combine OCR results from baseline and fine-tuned models and calculate CER statistics.

This script reads the baseline and fine-tuned model prediction CSV files,
combines them into a single CSV with CER calculations for each row,
and computes overall statistics for both models.

Enhanced with comprehensive evaluation metrics including:
- CER bucket distribution
- Perfect/near-perfect prediction counts
- Word Error Rate (WER)
- Accuracy at various thresholds
- Quartile analysis
- Improvement magnitude analysis
"""

import pandas as pd
import numpy as np
import jiwer
from pathlib import Path
from typing import Tuple, Dict, Any, List


def compute_cer(reference: str, hypothesis: str) -> float:
    """
    Compute the Character Error Rate between reference and hypothesis strings.
    
    Args:
        reference: The ground truth text
        hypothesis: The predicted text
        
    Returns:
        The CER as a float between 0 and 1 (or higher if very poor)
    """
    # Handle None or empty strings
    if reference is None:
        reference = ""
    if hypothesis is None:
        hypothesis = ""
    
    # Convert to string and strip whitespace
    reference = str(reference).strip()
    hypothesis = str(hypothesis).strip()
    
    # If both are empty, CER is 0
    if not reference and not hypothesis:
        return 0.0
    
    # If reference is empty but hypothesis is not, CER is undefined (use length of hypothesis)
    if not reference:
        return float(len(hypothesis))
    
    return jiwer.cer(reference, hypothesis)


def compute_wer(reference: str, hypothesis: str) -> float:
    """
    Compute the Word Error Rate between reference and hypothesis strings.
    
    Args:
        reference: The ground truth text
        hypothesis: The predicted text
        
    Returns:
        The WER as a float between 0 and 1 (or higher if very poor)
    """
    # Handle None or empty strings
    if reference is None:
        reference = ""
    if hypothesis is None:
        hypothesis = ""
    
    # Convert to string and strip whitespace
    reference = str(reference).strip()
    hypothesis = str(hypothesis).strip()
    
    # If both are empty, WER is 0
    if not reference and not hypothesis:
        return 0.0
    
    # If reference is empty but hypothesis is not
    if not reference:
        return float(len(hypothesis.split()))
    
    return jiwer.wer(reference, hypothesis)


def compute_cer_buckets(cer_values: pd.Series) -> Dict[str, Dict[str, Any]]:
    """
    Compute the distribution of CER values across different buckets.
    
    Args:
        cer_values: Series of CER values
        
    Returns:
        Dictionary with bucket ranges and their counts/percentages
    """
    total = len(cer_values)
    buckets = {
        "0.0 (Perfect)": (cer_values == 0.0).sum(),
        "0.0-0.1 (Excellent)": ((cer_values > 0.0) & (cer_values <= 0.1)).sum(),
        "0.1-0.2 (Good)": ((cer_values > 0.1) & (cer_values <= 0.2)).sum(),
        "0.2-0.3 (Fair)": ((cer_values > 0.2) & (cer_values <= 0.3)).sum(),
        "0.3-0.4 (Poor)": ((cer_values > 0.3) & (cer_values <= 0.4)).sum(),
        "0.4-0.5 (Very Poor)": ((cer_values > 0.4) & (cer_values <= 0.5)).sum(),
        "0.5-0.75 (Bad)": ((cer_values > 0.5) & (cer_values <= 0.75)).sum(),
        "0.75-1.0 (Very Bad)": ((cer_values > 0.75) & (cer_values <= 1.0)).sum(),
        ">1.0 (Extremely Bad)": (cer_values > 1.0).sum(),
    }
    
    result = {}
    for bucket_name, count in buckets.items():
        result[bucket_name] = {
            "count": count,
            "percentage": (count / total * 100) if total > 0 else 0
        }
    
    return result


def compute_accuracy_at_thresholds(cer_values: pd.Series) -> Dict[str, float]:
    """
    Compute accuracy (% of samples below threshold) at various CER thresholds.
    
    Args:
        cer_values: Series of CER values
        
    Returns:
        Dictionary with thresholds and accuracy percentages
    """
    total = len(cer_values)
    thresholds = [0.0, 0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.5]
    
    result = {}
    for threshold in thresholds:
        if threshold == 0.0:
            count = (cer_values == 0.0).sum()
            label = f"Perfect (CER=0)"
        else:
            count = (cer_values <= threshold).sum()
            label = f"CER ≤ {threshold}"
        
        result[label] = (count / total * 100) if total > 0 else 0
    
    return result


def compute_extended_statistics(cer_values: pd.Series, ground_truths: pd.Series, 
                                predictions: pd.Series) -> Dict[str, Any]:
    """
    Compute extended statistics including quartiles, WER, and more.
    
    Args:
        cer_values: Series of CER values
        ground_truths: Series of ground truth texts
        predictions: Series of predicted texts
        
    Returns:
        Dictionary containing extended statistics
    """
    # Compute WER values
    wer_values = []
    for idx in range(len(ground_truths)):
        gt = ground_truths.iloc[idx]
        pred = predictions.iloc[idx]
        wer = compute_wer(gt, pred)
        wer_values.append(wer)
    wer_series = pd.Series(wer_values)
    
    # Compute character counts
    total_gt_chars = sum(len(str(gt).strip()) for gt in ground_truths.fillna(""))
    total_pred_chars = sum(len(str(pred).strip()) for pred in predictions.fillna(""))
    
    # Compute word counts
    total_gt_words = sum(len(str(gt).strip().split()) for gt in ground_truths.fillna(""))
    total_pred_words = sum(len(str(pred).strip().split()) for pred in predictions.fillna(""))
    
    stats = {
        # Quartile analysis
        "25th Percentile (Q1)": f"{cer_values.quantile(0.25):.4f}",
        "50th Percentile (Q2/Median)": f"{cer_values.quantile(0.50):.4f}",
        "75th Percentile (Q3)": f"{cer_values.quantile(0.75):.4f}",
        "90th Percentile": f"{cer_values.quantile(0.90):.4f}",
        "95th Percentile": f"{cer_values.quantile(0.95):.4f}",
        "Interquartile Range (IQR)": f"{cer_values.quantile(0.75) - cer_values.quantile(0.25):.4f}",
        
        # WER statistics
        "Average WER": f"{wer_series.mean():.4f} ({wer_series.mean() * 100:.2f}%)",
        "Median WER": f"{wer_series.median():.4f} ({wer_series.median() * 100:.2f}%)",
        
        # Character/Word counts
        "Total Ground Truth Characters": str(total_gt_chars),
        "Total Predicted Characters": str(total_pred_chars),
        "Character Count Difference": str(abs(total_gt_chars - total_pred_chars)),
        "Total Ground Truth Words": str(total_gt_words),
        "Total Predicted Words": str(total_pred_words),
    }
    
    return stats, wer_series


def compute_statistics(cer_values: pd.Series, ground_truths: pd.Series, 
                       predictions: pd.Series) -> Dict[str, Any]:
    """
    Compute overall statistics for a model's CER values.
    
    Args:
        cer_values: Series of CER values for each row
        ground_truths: Series of ground truth texts
        predictions: Series of predicted texts
        
    Returns:
        Dictionary containing all statistics
    """
    # Compute Overall CER (on concatenated strings for proper weighting)
    all_ground_truth = " ".join(ground_truths.fillna("").astype(str).tolist())
    all_predictions = " ".join(predictions.fillna("").astype(str).tolist())
    overall_cer = compute_cer(all_ground_truth, all_predictions)
    
    stats = {
        "Overall CER (Concatenated)": f"{overall_cer:.4f} ({overall_cer * 100:.2f}%)",
        "Average CER per Row": f"{cer_values.mean():.4f} ({cer_values.mean() * 100:.2f}%)",
        "Median CER": f"{cer_values.median():.4f} ({cer_values.median() * 100:.2f}%)",
        "Max CER": f"{cer_values.max():.4f} ({cer_values.max() * 100:.2f}%)",
        "Min CER": f"{cer_values.min():.4f} ({cer_values.min() * 100:.2f}%)",
        "Std Dev": f"{cer_values.std():.4f}",
        "Total Samples": str(len(cer_values)),
    }
    
    return stats


def print_cer_bucket_distribution(baseline_buckets: Dict, finetuned_buckets: Dict):
    """
    Print a formatted comparison of CER bucket distributions.
    """
    print("\n" + "=" * 100)
    print("CER BUCKET DISTRIBUTION COMPARISON")
    print("=" * 100)
    print(f"\n{'Bucket':<25} {'Baseline Count':<15} {'Baseline %':<12} {'Finetuned Count':<15} {'Finetuned %':<12} {'Δ Count':<10}")
    print("-" * 100)
    
    for bucket_name in baseline_buckets.keys():
        b_count = baseline_buckets[bucket_name]["count"]
        b_pct = baseline_buckets[bucket_name]["percentage"]
        f_count = finetuned_buckets[bucket_name]["count"]
        f_pct = finetuned_buckets[bucket_name]["percentage"]
        delta = f_count - b_count
        delta_str = f"+{delta}" if delta > 0 else str(delta)
        
        print(f"{bucket_name:<25} {b_count:<15} {b_pct:>10.1f}% {f_count:<15} {f_pct:>10.1f}% {delta_str:<10}")


def print_accuracy_comparison(baseline_acc: Dict, finetuned_acc: Dict):
    """
    Print a formatted comparison of accuracy at different thresholds.
    """
    print("\n" + "=" * 100)
    print("ACCURACY AT DIFFERENT CER THRESHOLDS")
    print("=" * 100)
    print(f"\n{'Threshold':<25} {'Baseline %':<15} {'Finetuned %':<15} {'Improvement':<15}")
    print("-" * 100)
    
    for threshold in baseline_acc.keys():
        b_acc = baseline_acc[threshold]
        f_acc = finetuned_acc[threshold]
        improvement = f_acc - b_acc
        imp_str = f"+{improvement:.1f}%" if improvement > 0 else f"{improvement:.1f}%"
        
        print(f"{threshold:<25} {b_acc:>12.1f}% {f_acc:>14.1f}% {imp_str:>14}")


def print_extended_statistics(baseline_stats: Dict, finetuned_stats: Dict):
    """
    Print extended statistics comparison.
    """
    print("\n" + "=" * 100)
    print("EXTENDED STATISTICS COMPARISON")
    print("=" * 100)
    print(f"\n{'Metric':<35} {'Baseline':<25} {'Finetuned':<25}")
    print("-" * 100)
    
    for metric in baseline_stats.keys():
        b_val = baseline_stats[metric]
        f_val = finetuned_stats[metric]
        print(f"{metric:<35} {b_val:<25} {f_val:<25}")


def compute_improvement_analysis(baseline_cer: pd.Series, finetuned_cer: pd.Series) -> Dict:
    """
    Analyze the improvement patterns between baseline and finetuned models.
    """
    improvement = baseline_cer - finetuned_cer
    
    # Categorize improvements
    large_improvement = (improvement >= 0.3).sum()  # 30%+ improvement
    moderate_improvement = ((improvement >= 0.1) & (improvement < 0.3)).sum()  # 10-30%
    small_improvement = ((improvement > 0) & (improvement < 0.1)).sum()  # 0-10%
    no_change = (improvement == 0).sum()
    small_regression = ((improvement < 0) & (improvement > -0.1)).sum()  # 0-10% worse
    large_regression = (improvement <= -0.1).sum()  # 10%+ worse
    
    total = len(improvement)
    
    return {
        "Large Improvement (≥30%)": {"count": large_improvement, "pct": large_improvement/total*100},
        "Moderate Improvement (10-30%)": {"count": moderate_improvement, "pct": moderate_improvement/total*100},
        "Small Improvement (0-10%)": {"count": small_improvement, "pct": small_improvement/total*100},
        "No Change": {"count": no_change, "pct": no_change/total*100},
        "Small Regression (0-10%)": {"count": small_regression, "pct": small_regression/total*100},
        "Large Regression (≥10%)": {"count": large_regression, "pct": large_regression/total*100},
        "Average Improvement": improvement.mean(),
        "Median Improvement": improvement.median(),
        "Max Improvement": improvement.max(),
        "Max Regression": improvement.min(),
    }


def print_improvement_analysis(analysis: Dict):
    """
    Print the improvement analysis.
    """
    print("\n" + "=" * 100)
    print("IMPROVEMENT MAGNITUDE ANALYSIS (Baseline CER - Finetuned CER)")
    print("=" * 100)
    
    categories = [
        "Large Improvement (≥30%)",
        "Moderate Improvement (10-30%)",
        "Small Improvement (0-10%)",
        "No Change",
        "Small Regression (0-10%)",
        "Large Regression (≥10%)",
    ]
    
    print(f"\n{'Category':<35} {'Count':<10} {'Percentage':<15}")
    print("-" * 60)
    
    for cat in categories:
        data = analysis[cat]
        print(f"{cat:<35} {data['count']:<10} {data['pct']:>10.1f}%")
    
    print("\n" + "-" * 60)
    print(f"Average Improvement per Sample:  {analysis['Average Improvement']:.4f} ({analysis['Average Improvement']*100:.2f}%)")
    print(f"Median Improvement per Sample:   {analysis['Median Improvement']:.4f} ({analysis['Median Improvement']*100:.2f}%)")
    print(f"Best Single Improvement:         {analysis['Max Improvement']:.4f} ({analysis['Max Improvement']*100:.2f}%)")
    print(f"Worst Single Regression:         {analysis['Max Regression']:.4f} ({analysis['Max Regression']*100:.2f}%)")


def combine_ocr_results(baseline_path: Path, finetuned_path: Path, 
                        output_path: Path) -> Tuple[pd.DataFrame, Dict, Dict]:
    """
    Combine baseline and fine-tuned OCR results and calculate CER statistics.
    
    Args:
        baseline_path: Path to baseline results CSV
        finetuned_path: Path to fine-tuned results CSV
        output_path: Path to save the combined CSV
        
    Returns:
        Tuple of (combined DataFrame, baseline stats dict, finetuned stats dict)
    """
    print("=" * 80)
    print("COMBINING OCR RESULTS AND CALCULATING CER STATISTICS")
    print("=" * 80)
    
    # Read both CSV files
    print(f"\nReading baseline results from: {baseline_path}")
    baseline_df = pd.read_csv(baseline_path)
    print(f"  Columns: {baseline_df.columns.tolist()}")
    print(f"  Rows: {len(baseline_df)}")
    
    print(f"\nReading fine-tuned results from: {finetuned_path}")
    finetuned_df = pd.read_csv(finetuned_path)
    print(f"  Columns: {finetuned_df.columns.tolist()}")
    print(f"  Rows: {len(finetuned_df)}")
    
    # Ensure both DataFrames have the same number of rows by using the minimum
    min_rows = min(len(baseline_df), len(finetuned_df))
    if len(baseline_df) != len(finetuned_df):
        print(f"\n⚠️ Warning: Row count mismatch. Using {min_rows} rows for comparison.")
        baseline_df = baseline_df.head(min_rows)
        finetuned_df = finetuned_df.head(min_rows)
    
    # Create combined DataFrame
    combined_df = pd.DataFrame()
    
    # Column 1: Ground Truth (from baseline, assuming both have the same ground truth)
    combined_df["Ground_Truth"] = baseline_df["Ground Truth"]
    
    # Column 2: Baseline Predictions
    combined_df["Baseline_Prediction"] = baseline_df["Prediction"]
    
    # Column 3: Fine-tuned Predictions
    combined_df["Finetuned_Prediction"] = finetuned_df["Prediction"]
    
    # Column 4: Baseline CER for each row
    print("\nCalculating CER for baseline model...")
    baseline_cer_values = []
    for idx in range(len(combined_df)):
        gt = combined_df.loc[idx, "Ground_Truth"]
        pred = combined_df.loc[idx, "Baseline_Prediction"]
        cer = compute_cer(gt, pred)
        baseline_cer_values.append(cer)
    combined_df["Baseline_CER"] = baseline_cer_values
    
    # Column 5: Fine-tuned CER for each row
    print("Calculating CER for fine-tuned model...")
    finetuned_cer_values = []
    for idx in range(len(combined_df)):
        gt = combined_df.loc[idx, "Ground_Truth"]
        pred = combined_df.loc[idx, "Finetuned_Prediction"]
        cer = compute_cer(gt, pred)
        finetuned_cer_values.append(cer)
    combined_df["Finetuned_CER"] = finetuned_cer_values
    
    # Compute statistics for both models
    print("\nComputing overall statistics...")
    baseline_stats = compute_statistics(
        combined_df["Baseline_CER"],
        combined_df["Ground_Truth"],
        combined_df["Baseline_Prediction"]
    )
    
    finetuned_stats = compute_statistics(
        combined_df["Finetuned_CER"],
        combined_df["Ground_Truth"],
        combined_df["Finetuned_Prediction"]
    )
    
    # Compute extended statistics (including WER)
    print("Computing extended statistics...")
    baseline_ext_stats, baseline_wer = compute_extended_statistics(
        combined_df["Baseline_CER"],
        combined_df["Ground_Truth"],
        combined_df["Baseline_Prediction"]
    )
    
    finetuned_ext_stats, finetuned_wer = compute_extended_statistics(
        combined_df["Finetuned_CER"],
        combined_df["Ground_Truth"],
        combined_df["Finetuned_Prediction"]
    )
    
    # Compute CER bucket distributions
    print("Computing CER bucket distributions...")
    baseline_buckets = compute_cer_buckets(combined_df["Baseline_CER"])
    finetuned_buckets = compute_cer_buckets(combined_df["Finetuned_CER"])
    
    # Compute accuracy at different thresholds
    print("Computing accuracy at different CER thresholds...")
    baseline_accuracy = compute_accuracy_at_thresholds(combined_df["Baseline_CER"])
    finetuned_accuracy = compute_accuracy_at_thresholds(combined_df["Finetuned_CER"])
    
    # Compute improvement analysis
    print("Computing improvement analysis...")
    improvement_analysis = compute_improvement_analysis(
        combined_df["Baseline_CER"],
        combined_df["Finetuned_CER"]
    )
    
    # Add WER columns to the DataFrame
    combined_df["Baseline_WER"] = baseline_wer
    combined_df["Finetuned_WER"] = finetuned_wer
    
    # Create columns for statistics (only fill first rows)
    baseline_stats_column = [""] * len(combined_df)
    finetuned_stats_column = [""] * len(combined_df)
    
    stat_keys = list(baseline_stats.keys())
    for i, key in enumerate(stat_keys):
        if i < len(combined_df):
            baseline_stats_column[i] = f"{key}: {baseline_stats[key]}"
            finetuned_stats_column[i] = f"{key}: {finetuned_stats[key]}"
    
    combined_df["Baseline_Statistics"] = baseline_stats_column
    combined_df["Finetuned_Statistics"] = finetuned_stats_column
    
    # Save combined DataFrame
    combined_df.to_csv(output_path, index=False)
    print(f"\n✅ Combined results saved to: {output_path}")
    
    # Print statistics comparison
    print("\n" + "=" * 80)
    print("BASELINE MODEL STATISTICS")
    print("=" * 80)
    for key, value in baseline_stats.items():
        print(f"  {key}: {value}")
    
    print("\n" + "=" * 80)
    print("FINE-TUNED MODEL STATISTICS")
    print("=" * 80)
    for key, value in finetuned_stats.items():
        print(f"  {key}: {value}")
    
    # Print improvement metrics
    print("\n" + "=" * 80)
    print("IMPROVEMENT METRICS (BASIC)")
    print("=" * 80)
    
    baseline_avg = combined_df["Baseline_CER"].mean()
    finetuned_avg = combined_df["Finetuned_CER"].mean()
    improvement = baseline_avg - finetuned_avg
    relative_improvement = (improvement / baseline_avg) * 100 if baseline_avg > 0 else 0
    
    print(f"  Baseline Average CER:   {baseline_avg:.4f} ({baseline_avg * 100:.2f}%)")
    print(f"  Fine-tuned Average CER: {finetuned_avg:.4f} ({finetuned_avg * 100:.2f}%)")
    print(f"  Absolute Improvement:   {improvement:.4f} ({improvement * 100:.2f}%)")
    print(f"  Relative Improvement:   {relative_improvement:.2f}%")
    
    # Count samples where fine-tuned outperforms baseline
    improved_count = (combined_df["Finetuned_CER"] < combined_df["Baseline_CER"]).sum()
    same_count = (combined_df["Finetuned_CER"] == combined_df["Baseline_CER"]).sum()
    worse_count = (combined_df["Finetuned_CER"] > combined_df["Baseline_CER"]).sum()
    
    print(f"\n  Samples where fine-tuned is better:  {improved_count} ({improved_count/len(combined_df)*100:.1f}%)")
    print(f"  Samples with same performance:        {same_count} ({same_count/len(combined_df)*100:.1f}%)")
    print(f"  Samples where baseline is better:     {worse_count} ({worse_count/len(combined_df)*100:.1f}%)")
    
    # ========== ENHANCED EVALUATION METRICS ==========
    
    # Print CER bucket distribution comparison
    print_cer_bucket_distribution(baseline_buckets, finetuned_buckets)
    
    # Print accuracy at different thresholds
    print_accuracy_comparison(baseline_accuracy, finetuned_accuracy)
    
    # Print extended statistics comparison
    print_extended_statistics(baseline_ext_stats, finetuned_ext_stats)
    
    # Print improvement magnitude analysis
    print_improvement_analysis(improvement_analysis)
    
    # Print summary
    print("\n" + "=" * 100)
    print("EVALUATION SUMMARY")
    print("=" * 100)
    print(f"""
📊 Total Samples Evaluated: {len(combined_df)}

🎯 Overall Performance:
   • Baseline CER:   {baseline_avg:.4f} ({baseline_avg*100:.2f}%)
   • Finetuned CER:  {finetuned_avg:.4f} ({finetuned_avg*100:.2f}%)
   • Improvement:    {improvement:.4f} ({relative_improvement:.1f}% relative)

📈 Quality Breakdown (Finetuned Model):
   • Perfect (CER=0):      {finetuned_buckets['0.0 (Perfect)']['count']} samples ({finetuned_buckets['0.0 (Perfect)']['percentage']:.1f}%)
   • Excellent (CER≤0.1):  {finetuned_buckets['0.0 (Perfect)']['count'] + finetuned_buckets['0.0-0.1 (Excellent)']['count']} samples ({finetuned_buckets['0.0 (Perfect)']['percentage'] + finetuned_buckets['0.0-0.1 (Excellent)']['percentage']:.1f}%)
   • Good (CER≤0.2):       {sum(finetuned_buckets[k]['count'] for k in ['0.0 (Perfect)', '0.0-0.1 (Excellent)', '0.1-0.2 (Good)'])} samples

🔄 Improvement Analysis:
   • Improved:  {improved_count} samples ({improved_count/len(combined_df)*100:.1f}%)
   • Same:      {same_count} samples ({same_count/len(combined_df)*100:.1f}%)
   • Regressed: {worse_count} samples ({worse_count/len(combined_df)*100:.1f}%)
""")
    
    return combined_df, baseline_stats, finetuned_stats


if __name__ == "__main__":
    # Default paths - adjust as needed
    baseline_path = Path("evaluation/ocr_baseline_results_comparison.csv")
    finetuned_path = Path("evaluation/ocr_finetuned_results_comparison.csv")
    output_path = Path("evaluation/ocr_combined_results_with_cer.csv")
    
    # Run the evaluation
    combined_df, baseline_stats, finetuned_stats = combine_ocr_results(
        baseline_path, finetuned_path, output_path
    )
