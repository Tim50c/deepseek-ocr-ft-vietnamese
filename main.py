from pathlib import Path
from combine_ocr_results import combine_ocr_results
from combine_ocr_results import compute_cer

def main():
    """Main function to run the OCR results combination."""
    # Get the paths to the CSV files
    script_dir = Path(__file__).parent
    evaluation_dir = script_dir / "evaluation"
    
    baseline_path = evaluation_dir / "ocr_baseline_results_comparison.csv"
    finetuned_path = evaluation_dir / "ocr_finetuned_results_comparison.csv"
    output_path = evaluation_dir / "ocr_combined_results_with_cer.csv"
    
    # Check if input files exist
    if not baseline_path.exists():
        print(f"❌ Error: Baseline file not found: {baseline_path}")
        return None, None, None
    
    if not finetuned_path.exists():
        print(f"❌ Error: Fine-tuned file not found: {finetuned_path}")
        return None, None, None
    
    # Run the combination and analysis
    combined_df, baseline_stats, finetuned_stats = combine_ocr_results(
        baseline_path, finetuned_path, output_path
    )
    
    return combined_df, baseline_stats, finetuned_stats


if __name__ == "__main__":
    combined_df, baseline_stats, finetuned_stats = main()
