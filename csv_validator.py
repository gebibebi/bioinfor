"""
CSV Data Validator for Tumor Modeling Project
Run this script BEFORE running the main analysis to check your 15 CSV files.
"""

import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

def validate_csv_files(data_folder='digitized_data'):
    """
    Validate all 15 CSV files before running main analysis.
    """
    
    print("\n" + "="*80)
    print("CSV DATA VALIDATION TOOL")
    print("="*80 + "\n")
    
    # Expected files
    tumor_types = ['u343', 'u87mg', 'c33a', 'hep3b', 'a549']
    treatments = ['pbs', 'ade1b', 'rlx']
    
    expected_files = []
    for treatment in treatments:
        for tumor in tumor_types:
            expected_files.append(f"{treatment}_{tumor}.csv")
    
    # Check if folder exists
    if not os.path.exists(data_folder):
        print(f"❌ ERROR: Folder '{data_folder}' not found!")
        print(f"   Please create it and add your CSV files.\n")
        return False
    
    # Get all CSV files in folder
    actual_files = [f for f in os.listdir(data_folder) if f.endswith('.csv')]
    
    print(f"📁 Folder: {os.path.abspath(data_folder)}")
    print(f"📊 Found {len(actual_files)} CSV files\n")
    
    # Track issues
    issues = []
    valid_files = []
    
    # Check each expected file
    print("Checking files:")
    print("-" * 80)
    
    for expected_file in expected_files:
        filepath = os.path.join(data_folder, expected_file)
        
        # Check if file exists (case-insensitive)
        found = False
        actual_name = None
        for actual_file in actual_files:
            if actual_file.lower() == expected_file.lower():
                found = True
                actual_name = actual_file
                break
        
        if not found:
            print(f"❌ MISSING: {expected_file}")
            issues.append(f"Missing file: {expected_file}")
            continue
        
        # Load and validate file
        try:
            filepath_actual = os.path.join(data_folder, actual_name)
            df = pd.read_csv(filepath_actual, header=None)  # не считываем заголовок
            df.columns = ['time', 'volume']  # присваиваем имена колонок

            
            # Check columns
            if 'time' in df.columns and 'volume' in df.columns:
                col_names = ['time', 'volume']
            elif 'X' in df.columns and 'Y' in df.columns:
                col_names = ['X', 'Y']
                df = df.rename(columns={'X': 'time', 'Y': 'volume'})
            elif 'x' in df.columns and 'y' in df.columns:
                col_names = ['x', 'y']
                df = df.rename(columns={'x': 'time', 'y': 'volume'})
            else:
                print(f"❌ INVALID: {actual_name} - Wrong columns: {list(df.columns)}")
                issues.append(f"{actual_name}: Expected 'time,volume' or 'X,Y', got {list(df.columns)}")
                continue
            
            # Check data quality
            n_points = len(df)
            time_range = (df['time'].min(), df['time'].max())
            vol_range = (df['volume'].min(), df['volume'].max())
            has_nan = df.isnull().any().any()
            
            # Validate ranges
            warnings = []
            if time_range[0] < -1 or time_range[1] > 100:
                warnings.append(f"unusual time range {time_range}")
            if vol_range[0] < -10 or vol_range[1] > 5000:
                warnings.append(f"unusual volume range {vol_range}")
            if n_points < 3:
                warnings.append(f"only {n_points} points")
            if has_nan:
                warnings.append("contains NaN values")
            
            if warnings:
                print(f"⚠️  WARNING: {actual_name} - {', '.join(warnings)}")
                issues.append(f"{actual_name}: {', '.join(warnings)}")
            else:
                print(f"✅ VALID:   {actual_name:20s} ({n_points:2d} points, "
                      f"time: {time_range[0]:.1f}-{time_range[1]:.1f}, "
                      f"vol: {vol_range[0]:.1f}-{vol_range[1]:.1f})")
                valid_files.append(actual_name)
        
        except Exception as e:
            print(f"❌ ERROR:   {actual_name} - {str(e)}")
            issues.append(f"{actual_name}: {str(e)}")
    
    print("-" * 80)
    print(f"\nSummary: {len(valid_files)}/15 files valid")
    
    if issues:
        print(f"\n⚠️  Found {len(issues)} issues:")
        for issue in issues:
            print(f"   - {issue}")
        print("\nPlease fix these issues before running the main analysis.\n")
        return False
    else:
        print("\n✅ All files validated successfully!")
        print("   You can now run the main analysis script.\n")
        return True


def visualize_raw_data(data_folder='digitized_data'):
    """
    Create quick visualization of all raw data to check for obvious errors.
    """
    
    print("\n" + "="*80)
    print("CREATING RAW DATA VISUALIZATION")
    print("="*80 + "\n")
    
    tumor_types = ['u343', 'u87mg', 'c33a', 'hep3b', 'a549']
    treatments = {
        'pbs': {'color': '#dc2626', 'label': 'PBS'},
        'ade1b': {'color': '#2563eb', 'label': 'Ad-ΔE1B'},
        'rlx': {'color': '#16a34a', 'label': 'Ad-ΔE1B-RLX'}
    }
    
    fig, axes = plt.subplots(3, 5, figsize=(20, 12))
    
    for i, tumor in enumerate(tumor_types):
        for j, (treatment, style) in enumerate(treatments.items()):
            ax = axes[j, i]
            
            # Try to load file
            filename = f"{treatment}_{tumor}.csv"
            filepath = os.path.join(data_folder, filename)
            
            # Try case-insensitive
            if not os.path.exists(filepath):
                for f in os.listdir(data_folder):
                    if f.lower() == filename.lower():
                        filepath = os.path.join(data_folder, f)
                        break
            
            if os.path.exists(filepath):
                try:
                    df = pd.read_csv(filepath, header=None)
                    df.columns = ['time', 'volume']

                    
                    # Handle different column names
                    if 'X' in df.columns:
                        df = df.rename(columns={'X': 'time', 'Y': 'volume'})
                    elif 'x' in df.columns:
                        df = df.rename(columns={'x': 'time', 'y': 'volume'})
                    
                    ax.plot(df['time'], df['volume'], 'o-', 
                           color=style['color'], linewidth=2, markersize=6,
                           label=style['label'])
                    ax.set_xlabel('Days', fontsize=9)
                    ax.set_ylabel('Volume (mm³)', fontsize=9)
                    ax.grid(alpha=0.3)
                    
                    # Title only on top row
                    if j == 0:
                        ax.set_title(tumor.upper(), fontsize=11, fontweight='bold')
                    
                    # Treatment label on left
                    if i == 0:
                        ax.text(-0.3, 0.5, style['label'], 
                               transform=ax.transAxes,
                               fontsize=10, fontweight='bold',
                               rotation=90, va='center')
                
                except Exception as e:
                    ax.text(0.5, 0.5, f'ERROR\n{str(e)[:20]}', 
                           transform=ax.transAxes,
                           ha='center', va='center', color='red',
                           fontsize=9)
                    ax.set_xticks([])
                    ax.set_yticks([])
            else:
                ax.text(0.5, 0.5, 'FILE\nNOT FOUND', 
                       transform=ax.transAxes,
                       ha='center', va='center', color='red',
                       fontsize=10, fontweight='bold')
                ax.set_xticks([])
                ax.set_yticks([])
    
    plt.suptitle('Raw Data Overview - All Tumor Types and Treatments', 
                fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig('raw_data_overview.png', dpi=300, bbox_inches='tight')
    print("✅ Saved: raw_data_overview.png")
    print("   Review this figure to check for obvious data issues.\n")
    plt.show()


def create_data_summary_table(data_folder='digitized_data'):
    """
    Create summary statistics table for all data files.
    """
    
    print("\n" + "="*80)
    print("DATA SUMMARY STATISTICS")
    print("="*80 + "\n")
    
    tumor_types = ['u343', 'u87mg', 'c33a', 'hep3b', 'a549']
    treatments = ['pbs', 'ade1b', 'rlx']
    
    summary_data = []
    
    for tumor in tumor_types:
        for treatment in treatments:
            filename = f"{treatment}_{tumor}.csv"
            filepath = os.path.join(data_folder, filename)
            
            # Case-insensitive search
            if not os.path.exists(filepath):
                for f in os.listdir(data_folder):
                    if f.lower() == filename.lower():
                        filepath = os.path.join(data_folder, f)
                        break
            
            if os.path.exists(filepath):
                try:
                    df = pd.read_csv(filepath, header=None)
                    df.columns = ['time', 'volume']

                    if 'X' in df.columns:
                        df = df.rename(columns={'X': 'time', 'Y': 'volume'})
                    elif 'x' in df.columns:
                        df = df.rename(columns={'x': 'time', 'y': 'volume'})
                    
                    summary_data.append({
                        'Tumor': tumor.upper(),
                        'Treatment': treatment.upper(),
                        'N_points': len(df),
                        'Time_min': df['time'].min(),
                        'Time_max': df['time'].max(),
                        'Vol_initial': df['volume'].iloc[0],
                        'Vol_final': df['volume'].iloc[-1],
                        'Vol_max': df['volume'].max(),
                        'Vol_min': df['volume'].min()
                    })
                except:
                    pass
    
    if summary_data:
        df_summary = pd.DataFrame(summary_data)
        print(df_summary.to_string(index=False))
        df_summary.to_csv('data_summary_table.csv', index=False)
        print(f"\n✅ Saved: data_summary_table.csv\n")
    else:
        print("❌ No valid data files found!\n")


if __name__ == "__main__":
    
    print("""
    ╔════════════════════════════════════════════════════════════════════════════╗
    ║                        CSV DATA VALIDATION TOOL                            ║
    ║         Run this BEFORE the main analysis to check your data               ║
    ╚════════════════════════════════════════════════════════════════════════════╝
    """)
    
    data_folder = 'digitized_data'
    
    # Step 1: Validate all files
    all_valid = validate_csv_files(data_folder)
    
    # Step 2: Create data summary
    if all_valid:
        create_data_summary_table(data_folder)
    
    # Step 3: Visualize raw data
    try:
        visualize_raw_data(data_folder)
    except Exception as e:
        print(f"⚠️  Could not create visualization: {e}")
    
    # Final message
    print("="*80)
    if all_valid:
        print("✅ VALIDATION COMPLETE - Ready to run main analysis!")
        print("\nNext step: Run the main script:")
        print("   python tumor_model.py")
    else:
        print("❌ VALIDATION FAILED - Please fix the issues above")
        print("\nAfter fixing, run this validator again:")
        print("   python csv_validator.py")
    print("="*80 + "\n")