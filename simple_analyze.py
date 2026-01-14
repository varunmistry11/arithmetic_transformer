import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def simple_analyze_errors(df):
    """
    Simplified version of error analysis that works with mixed data types.
    """
    # Make a deep copy and convert all columns to strings explicitly
    df_str = df.copy()
    
    # Print the dtypes for debugging
    print("DataFrame dtypes:")
    print(df.dtypes)
    
    # Force all columns to be strings
    for col in df.columns:
        df_str[col] = df[col].astype(str)
    
    # Print after conversion
    print("DataFrame dtypes after conversion:")
    print(df_str.dtypes)
    
    # Check if conversion worked by testing string methods
    try:
        # Try to get the first character of each string
        print("First character of each 'actual' value:")
        print(df_str['actual'].str[0].head())
    except Exception as e:
        print(f"Error testing string conversion: {e}")
    
    # Basic error analysis
    df_str['is_correct'] = df_str['actual'] == df_str['predicted']
    
    # Get string lengths
    df_str['problem_length'] = df_str['problem'].str.len()
    df_str['actual_length'] = df_str['actual'].str.len()
    df_str['predicted_length'] = df_str['predicted'].str.len()
    
    # Determine operation type
    df_str['operation'] = df_str['problem'].apply(
        lambda x: 'addition' if '+' in x else 'subtraction' if '-' in x else 'unknown'
    )
    
    # Simple error categorization
    def simple_error_type(row):
        if row['is_correct']:
            return 'correct'
        elif not row['predicted']:
            return 'empty_prediction'
        elif row['actual_length'] != row['predicted_length']:
            return 'length_error'
        else:
            return 'other_error'
    
    df_str['error_type'] = df_str.apply(simple_error_type, axis=1)
    
    return df_str

def plot_simple_error_distribution(df, output_dir='plots'):
    """
    Plot simple error distribution.
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Count error types
    error_counts = df['error_type'].value_counts()
    
    # Plot error distribution
    plt.figure(figsize=(10, 6))
    sns.barplot(x=error_counts.index, y=error_counts.values)
    plt.title('Distribution of Error Types')
    plt.xlabel('Error Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/error_distribution.png")
    plt.close()
    
    return error_counts

def plot_simple_accuracy_by_factor(df, factor, title, output_dir='plots'):
    """
    Plot accuracy by a factor.
    """
    # Group by factor and calculate accuracy
    grouped = df.groupby(factor)['is_correct'].mean().reset_index()
    grouped['count'] = df.groupby(factor).size().values
    
    # Sort by factor value if numerical
    if pd.api.types.is_numeric_dtype(grouped[factor]):
        grouped = grouped.sort_values(factor)
    
    # Plot
    plt.figure(figsize=(10, 6))
    ax = sns.barplot(x=factor, y='is_correct', data=grouped)
    
    # Add count labels
    for i, (_, row) in enumerate(grouped.iterrows()):
        ax.text(i, row['is_correct'] + 0.02, f"n={row['count']}", 
                ha='center', va='bottom', color='black')
    
    plt.title(f'Accuracy by {title}')
    plt.xlabel(title)
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.1)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/accuracy_by_{factor}.png")
    plt.close()

def analyze_arithmetic_data(df, output_dir='results/analysis'):
    """
    Main function to analyze arithmetic data.
    """
    # Create output directory
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Analyze errors
    print("Analyzing errors with simplified approach...")
    analyzed_df = simple_analyze_errors(df)
    
    # Plot error distribution
    print("Plotting error distribution...")
    error_counts = plot_simple_error_distribution(analyzed_df, output_dir)
    
    # Plot accuracy by factors
    print("Plotting accuracy by factors...")
    plot_simple_accuracy_by_factor(analyzed_df, 'operation', 'Operation Type', output_dir)
    plot_simple_accuracy_by_factor(analyzed_df, 'problem_length', 'Problem Length', output_dir)
    plot_simple_accuracy_by_factor(analyzed_df, 'actual_length', 'Solution Length', output_dir)
    
    # Overall accuracy
    overall_accuracy = analyzed_df['is_correct'].mean()
    print(f"Overall accuracy: {overall_accuracy:.4f}")
    
    # Accuracy by operation
    op_accuracy = analyzed_df.groupby('operation')['is_correct'].mean()
    print("\nAccuracy by operation:")
    for op, acc in op_accuracy.items():
        print(f"- {op}: {acc:.4f}")
    
    # Save analysis results
    analyzed_df.to_csv(f"{output_dir}/simple_error_analysis.csv", index=False)
    
    # Save summary report
    with open(f"{output_dir}/analysis_summary.txt", 'w') as f:
        f.write("# Arithmetic Transformer Analysis Summary\n\n")
        
        f.write("## Overall Performance\n")
        f.write(f"- Exact Match Accuracy: {overall_accuracy:.4f}\n")
        f.write(f"- Total examples: {len(analyzed_df)}\n")
        f.write(f"- Correctly solved: {analyzed_df['is_correct'].sum()}\n\n")
        
        f.write("## Error Analysis\n")
        f.write("Error type distribution:\n")
        for error_type, count in error_counts.items():
            f.write(f"- {error_type}: {count} ({count/len(analyzed_df):.2%})\n")
        f.write("\n")
        
        f.write("## Operation Type Analysis\n")
        for op, acc in op_accuracy.items():
            f.write(f"- {op}: {acc:.4f}\n")
    
    print(f"Analysis complete. Results saved to {output_dir}/")
    
    return analyzed_df
