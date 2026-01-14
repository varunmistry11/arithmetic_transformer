import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import os
from collections import Counter
from sklearn.metrics import confusion_matrix
import re
from transformer_model import ArithmeticTransformer
from train import build_vocab, ArithmeticDataset, load_checkpoint
from torch.utils.data import DataLoader
import math

def load_predictions(file_path):
    """
    Load predictions from CSV file.
    
    Args:
        file_path: Path to predictions CSV
        
    Returns:
        DataFrame with problems, actual solutions, and predictions
    """
    return pd.read_csv(file_path)

def categorize_errors(row):
    """
    Categorize the type of error in the prediction.
    
    Args:
        row: DataFrame row with 'problem', 'actual', and 'predicted' columns
        
    Returns:
        Error category
    """
    problem = str(row['problem'])
    actual = str(row['actual'])
    predicted = str(row['predicted'])
    
    # Check if prediction is correct
    if actual == predicted:
        return 'correct'
    
    # Check for empty or incorrect length predictions
    if not predicted:
        return 'empty_prediction'
    
    if len(predicted) != len(actual):
        return 'length_error'
    
    # Check for off-by-one errors
    try:
        actual_num = int(actual)
        pred_num = int(predicted)
        if abs(actual_num - pred_num) == 1:
            return 'off_by_one'
    except:
        pass
    
    # Check for digit errors (only one or two digits are wrong)
    incorrect_digits = sum(a != p for a, p in zip(actual, predicted))
    if incorrect_digits == 1:
        return 'single_digit_error'
    if incorrect_digits == 2:
        return 'two_digit_error'
    
    # Check for sign errors
    if problem[0] == '-' and predicted[0] != '-' or problem[0] != '-' and predicted[0] == '-':
        return 'sign_error'
    
    # Check for carry/borrow errors
    if '+' in problem:
        # Addition problem
        operands = problem.split('+')
        try:
            # If the numbers differ at positions where carrying would happen
            a, b = int(operands[0]), int(operands[1])
            for i in range(min(len(actual), len(predicted))):
                if actual[-(i+1)] != predicted[-(i+1)]:
                    # Check if this position involved carrying
                    pos_a = int(operands[0][-(i+1)]) if i < len(operands[0]) else 0
                    pos_b = int(operands[1][-(i+1)]) if i < len(operands[1]) else 0
                    if pos_a + pos_b >= 10:
                        return 'carry_error'
        except:
            pass
    elif '-' in problem:
        # Subtraction problem
        operands = problem.split('-')
        try:
            # If the numbers differ at positions where borrowing would happen
            a, b = int(operands[0]), int(operands[1])
            for i in range(min(len(actual), len(predicted))):
                if actual[-(i+1)] != predicted[-(i+1)]:
                    # Check if this position involved borrowing
                    pos_a = int(operands[0][-(i+1)]) if i < len(operands[0]) else 0
                    pos_b = int(operands[1][-(i+1)]) if i < len(operands[1]) else 0
                    if pos_a < pos_b:
                        return 'borrow_error'
        except:
            pass
    
    # Check if the predicted value is a completely different operation
    if '+' in problem:
        operands = problem.split('+')
        try:
            a, b = int(operands[0]), int(operands[1])
            if int(predicted) == a - b:
                return 'wrong_operation'
        except:
            pass
    elif '-' in problem:
        operands = problem.split('-')
        try:
            a, b = int(operands[0]), int(operands[1])
            if int(predicted) == a + b:
                return 'wrong_operation'
        except:
            pass
    
    # If none of the above
    return 'other_error'

def analyze_errors(predictions_df):
    """
    Analyze and categorize errors in the predictions.
    
    Args:
        predictions_df: DataFrame with problems, actual solutions, and predictions
        
    Returns:
        DataFrame with error analysis
    """
    print(predictions_df.head())

    # Add column indicating correctness
    predictions_df['is_correct'] = predictions_df['actual'] == predictions_df['predicted']
    
    # Categorize errors
    predictions_df['error_type'] = predictions_df.apply(categorize_errors, axis=1)
    
    # Add problem length
    predictions_df['problem_length'] = predictions_df['problem'].apply(len)
    
    # Add actual solution length
    predictions_df['solution_length'] = predictions_df['actual'].apply(len)
    
    # Extract operation type
    def get_operation(problem):
        if '+' in problem:
            return 'addition'
        elif '-' in problem:
            return 'subtraction'
        else:
            return 'unknown'
    
    predictions_df['operation'] = predictions_df['problem'].apply(get_operation)
    
    # Extract operand lengths
    def get_max_operand_length(problem):
        if '+' in problem:
            operands = problem.split('+')
        elif '-' in problem:
            operands = problem.split('-')
        else:
            return len(problem)
        
        return max(len(operands[0]), len(operands[1]))
    
    predictions_df['max_operand_length'] = predictions_df['problem'].apply(get_max_operand_length)
    
    # Check for presence of carries in addition or borrows in subtraction
    def has_carry_borrow(problem, operation):
        if operation == 'addition':
            operands = problem.split('+')
            try:
                a = [int(digit) for digit in operands[0]]
                b = [int(digit) for digit in operands[1]]
                
                # Pad shorter operand with zeros
                if len(a) < len(b):
                    a = [0] * (len(b) - len(a)) + a
                elif len(b) < len(a):
                    b = [0] * (len(a) - len(b)) + b
                
                # Check for carries
                carry = 0
                for i in range(len(a)-1, -1, -1):
                    if a[i] + b[i] + carry >= 10:
                        return True
                    carry = (a[i] + b[i] + carry) // 10
                
                return False
            except:
                return None
        
        elif operation == 'subtraction':
            operands = problem.split('-')
            try:
                a = [int(digit) for digit in operands[0]]
                b = [int(digit) for digit in operands[1]]
                
                # Pad shorter operand with zeros
                if len(b) < len(a):
                    b = [0] * (len(a) - len(b)) + b
                
                # Check for borrows
                borrow = 0
                for i in range(len(a)-1, -1, -1):
                    if a[i] - borrow < b[i]:
                        return True
                    borrow = 1 if a[i] - borrow < b[i] else 0
                
                return False
            except:
                return None
        
        return None
    
    predictions_df['has_carry_borrow'] = predictions_df.apply(
        lambda row: has_carry_borrow(row['problem'], row['operation']), axis=1
    )
    
    # Check for negative results in subtraction
    def has_negative_result(problem, operation):
        if operation == 'subtraction':
            operands = problem.split('-')
            try:
                a = int(operands[0])
                b = int(operands[1])
                return a < b
            except:
                return None
        return None
    
    predictions_df['has_negative_result'] = predictions_df.apply(
        lambda row: has_negative_result(row['problem'], row['operation']), axis=1
    )
    
    # Add digit-level analysis
    def digit_comparison(actual, predicted):
        # Convert to strings and pad to same length
        actual_str = str(actual)
        predicted_str = str(predicted)
        
        max_len = max(len(actual_str), len(predicted_str))
        actual_padded = actual_str.zfill(max_len)
        predicted_padded = predicted_str.zfill(max_len)
        
        result = []
        for i in range(max_len):
            if i < len(actual_padded) and i < len(predicted_padded):
                result.append(actual_padded[i] == predicted_padded[i])
            else:
                result.append(False)
        
        return result
    
    # Apply only to rows where prediction is not empty
    digit_comparisons = predictions_df[predictions_df['predicted'] != ''].apply(
        lambda row: digit_comparison(row['actual'], row['predicted']), axis=1
    )
    
    # Add digit accuracy to DataFrame
    predictions_df['digit_accuracy'] = digit_comparisons.apply(
        lambda x: sum(x) / len(x) if len(x) > 0 else 0
    )
    
    return predictions_df

def plot_error_distribution(df, output_dir='plots'):
    """
    Plot the distribution of error types.
    
    Args:
        df: DataFrame with error analysis
        output_dir: Directory to save plots
    """
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Count error types
    error_counts = df['error_type'].value_counts()
    
    # Plot error distribution
    plt.figure(figsize=(12, 6))
    sns.barplot(x=error_counts.index, y=error_counts.values)
    plt.title('Distribution of Error Types')
    plt.xlabel('Error Type')
    plt.ylabel('Count')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(f"{output_dir}/error_distribution.png")
    plt.close()
    
    return error_counts

def plot_accuracy_by_factor(df, factor, title, output_dir='plots'):
    """
    Plot accuracy by a specific factor (e.g., problem length, operation).
    
    Args:
        df: DataFrame with error analysis
        factor: Column name to group by
        title: Plot title
        output_dir: Directory to save plots
    """
    # Group by factor and calculate accuracy
    grouped = df.groupby(factor)['is_correct'].mean().reset_index()
    grouped['count'] = df.groupby(factor).size().values
    
    # Sort by factor value if numerical
    if pd.api.types.is_numeric_dtype(grouped[factor]):
        grouped = grouped.sort_values(factor)
    
    # Plot
    plt.figure(figsize=(12, 6))
    ax = sns.barplot(x=factor, y='is_correct', data=grouped)
    
    # Add count labels on top of bars
    for i, (_, row) in enumerate(grouped.iterrows()):
        ax.text(i, row['is_correct'] + 0.02, f"n={row['count']}", 
                ha='center', va='bottom', color='black')
    
    plt.title(f'Accuracy by {title}')
    plt.xlabel(title)
    plt.ylabel('Accuracy')
    plt.ylim(0, 1.1)  # Leave space for count labels
    plt.tight_layout()
    plt.savefig(f"{output_dir}/accuracy_by_{factor}.png")
    plt.close()

def analyze_generalization(df):
    """
    Analyze how well the model generalizes to different input lengths.
    
    Args:
        df: DataFrame with error analysis
        
    Returns:
        DataFrame grouped by operand length
    """
    # Group by maximum operand length
    grouped = df.groupby('max_operand_length').agg({
        'is_correct': ['mean', 'count'],
        'error_type': lambda x: x.value_counts().to_dict()
    }).reset_index()
    
    # Rename columns for clarity
    grouped.columns = ['max_operand_length', 'accuracy', 'count', 'error_types']
    
    return grouped

def analyze_error_patterns(df):
    """
    Analyze patterns in errors.
    
    Args:
        df: DataFrame with error analysis
        
    Returns:
        Various statistics about error patterns
    """
    # Only look at incorrect predictions
    incorrect_df = df[~df['is_correct']]
    
    # Error types by operation
    error_by_operation = incorrect_df.groupby(['operation', 'error_type']).size().unstack().fillna(0)
    
    # Error types by length
    error_by_length = incorrect_df.groupby(['max_operand_length', 'error_type']).size().unstack().fillna(0)
    
    # Error types for problems with/without carries/borrows
    error_by_carry = incorrect_df.groupby(['has_carry_borrow', 'error_type']).size().unstack().fillna(0)
    
    # Error types for problems with/without negative results
    error_by_negative = incorrect_df.groupby(['has_negative_result', 'error_type']).size().unstack().fillna(0)
    
    return {
        'error_by_operation': error_by_operation,
        'error_by_length': error_by_length,
        'error_by_carry': error_by_carry,
        'error_by_negative': error_by_negative
    }

def analyze_digit_accuracy(df):
    """
    Analyze accuracy at the digit level.
    
    Args:
        df: DataFrame with error analysis
        
    Returns:
        Digit-level accuracy statistics
    """
    # Only consider predictions with same length as actual
    same_len_df = df[df['predicted'].str.len() == df['actual'].str.len()]
    
    # Get average accuracy by position
    digit_positions = []
    
    for _, row in same_len_df.iterrows():
        actual = row['actual']
        predicted = row['predicted']
        
        for i in range(len(actual)):
            digit_positions.append({
                'position': i - len(actual),  # Negative indices from right to left
                'correct': actual[i] == predicted[i],
                'length': len(actual),
                'operation': row['operation'],
                'has_carry_borrow': row['has_carry_borrow']
            })
    
    digit_pos_df = pd.DataFrame(digit_positions)
    
    # Calculate accuracy by position
    accuracy_by_position = digit_pos_df.groupby('position')['correct'].mean()
    
    # Calculate accuracy by position and operation
    accuracy_by_pos_op = digit_pos_df.groupby(['position', 'operation'])['correct'].mean().unstack()
    
    # Calculate accuracy by position and carry/borrow
    accuracy_by_pos_carry = digit_pos_df.groupby(['position', 'has_carry_borrow'])['correct'].mean().unstack()
    
    return {
        'accuracy_by_position': accuracy_by_position,
        'accuracy_by_pos_op': accuracy_by_pos_op,
        'accuracy_by_pos_carry': accuracy_by_pos_carry,
        'digit_positions_df': digit_pos_df
    }

def plot_digit_accuracy(digit_accuracy, output_dir='plots'):
    """
    Plot digit-level accuracy analysis.
    
    Args:
        digit_accuracy: Digit accuracy analysis from analyze_digit_accuracy
        output_dir: Directory to save plots
    """
    # Plot accuracy by digit position
    plt.figure(figsize=(10, 6))
    accuracy_by_position = digit_accuracy['accuracy_by_position']
    
    # Convert index to list for proper ordering
    positions = list(accuracy_by_position.index)
    positions.sort()  # Ensure positions are in order
    values = [accuracy_by_position[pos] for pos in positions]
    
    plt.bar(positions, values)
    plt.axhline(y=accuracy_by_position.mean(), color='r', linestyle='--', 
                label=f'Average: {accuracy_by_position.mean():.2f}')
    
    plt.title('Accuracy by Digit Position')
    plt.xlabel('Position (from right)')
    plt.ylabel('Accuracy')
    plt.legend()
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/accuracy_by_position.png")
    plt.close()
    
    # Plot accuracy by position and operation
    if 'accuracy_by_pos_op' in digit_accuracy:
        plt.figure(figsize=(12, 6))
        digit_accuracy['accuracy_by_pos_op'].plot(kind='bar')
        plt.title('Accuracy by Digit Position and Operation')
        plt.xlabel('Position (from right)')
        plt.ylabel('Accuracy')
        plt.legend(title='Operation')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/accuracy_by_position_operation.png")
        plt.close()
    
    # Plot accuracy by position and carry/borrow
    if 'accuracy_by_pos_carry' in digit_accuracy and not digit_accuracy['accuracy_by_pos_carry'].empty:
        plt.figure(figsize=(12, 6))
        digit_accuracy['accuracy_by_pos_carry'].plot(kind='bar')
        plt.title('Accuracy by Digit Position and Carry/Borrow Presence')
        plt.xlabel('Position (from right)')
        plt.ylabel('Accuracy')
        plt.legend(title='Has Carry/Borrow')
        plt.grid(axis='y', linestyle='--', alpha=0.7)
        plt.tight_layout()
        plt.savefig(f"{output_dir}/accuracy_by_position_carry.png")
        plt.close()

def run_ablation_study(test_path, vocab_path, checkpoint_dir, device='cuda'):
    """
    Run ablation studies to analyze impact of model design choices.
    
    Args:
        test_path: Path to test data
        vocab_path: Path to saved vocabularies
        checkpoint_dir: Directory with model checkpoints
        device: Device to run on
        
    Returns:
        Results of ablation studies
    """
    # Load vocabularies
    with open(vocab_path, 'rb') as f:
        input_vocab, output_vocab = torch.load(f)
    
    # Create test dataset
    test_dataset = ArithmeticDataset(test_path, input_vocab, output_vocab, 
                                   max_input_len=30, max_output_len=20)
    test_loader = DataLoader(test_dataset, batch_size=128)
    
    # Base configuration
    base_config = {
        'input_vocab_size': len(input_vocab),
        'output_vocab_size': len(output_vocab),
        'd_model': 256,
        'num_heads': 8,
        'num_encoder_layers': 4,
        'num_decoder_layers': 4,
        'd_ff': 1024,
        'max_seq_len': 100,
        'dropout': 0.1,
        'pad_idx': input_vocab['<pad>']
    }
    
    # Define variations for ablation study
    model_variations = [
        {'name': 'base', 'config': base_config.copy()},
        {'name': 'smaller_model', 'config': {**base_config, 'd_model': 128, 'num_heads': 4, 'd_ff': 512}},
        {'name': 'larger_model', 'config': {**base_config, 'd_model': 512, 'num_heads': 16, 'd_ff': 2048}},
        {'name': 'fewer_layers', 'config': {**base_config, 'num_encoder_layers': 2, 'num_decoder_layers': 2}},
        {'name': 'more_layers', 'config': {**base_config, 'num_encoder_layers': 6, 'num_decoder_layers': 6}},
        {'name': 'no_dropout', 'config': {**base_config, 'dropout': 0.0}},
        {'name': 'high_dropout', 'config': {**base_config, 'dropout': 0.3}}
    ]
    
    # Build and evaluate each model variation
    results = []
    for variation in model_variations:
        print(f"\nEvaluating variation: {variation['name']}")
        
        # Load model checkpoint if available or initialize from scratch
        model = ArithmeticTransformer(**variation['config']).to(device)
        
        checkpoint_path = f"{checkpoint_dir}/{variation['name']}.pt"
        if os.path.exists(checkpoint_path):
            # Load checkpoint
            optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)
            load_checkpoint(model, optimizer, checkpoint_path, device)
        else:
            print(f"No checkpoint found for {variation['name']}, skipping...")
            continue
        
        # Run inference
        all_problems, all_actual, all_predicted = inference(
            model, test_loader, input_vocab['<sos>'], input_vocab['<eos>'], 
            max_output_len=20, device=device
        )
        
        # Calculate metrics
        predictions_df = pd.DataFrame({
            'problem': all_problems,
            'actual': all_actual,
            'predicted': all_predicted
        })
        
        accuracy = (predictions_df['actual'] == predictions_df['predicted']).mean()
        
        results.append({
            'variation': variation['name'],
            'accuracy': accuracy,
            'predictions': predictions_df
        })
    
    return results

def analyze_ablation_results(ablation_results, output_dir='plots'):
    """
    Analyze and visualize ablation study results.
    
    Args:
        ablation_results: Results from run_ablation_study
        output_dir: Directory to save plots
    """
    # Extract accuracy for each variation
    variations = [result['variation'] for result in ablation_results]
    accuracies = [result['accuracy'] for result in ablation_results]
    
    # Plot accuracy comparison
    plt.figure(figsize=(12, 6))
    bars = plt.bar(variations, accuracies)
    
    # Highlight the base model
    if 'base' in variations:
        base_idx = variations.index('base')
        bars[base_idx].set_color('red')
    
    plt.title('Model Accuracy Across Different Configurations')
    plt.xlabel('Model Variation')
    plt.ylabel('Exact Match Accuracy')
    plt.xticks(rotation=45, ha='right')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/ablation_accuracy.png")
    plt.close()
    
    # Analyze error patterns for each variation
    error_patterns = {}
    for result in ablation_results:
        df = result['predictions']
        df['is_correct'] = df['actual'] == df['predicted']
        df = analyze_errors(df)
        
        # Get error type distribution
        error_dist = df['error_type'].value_counts(normalize=True)
        error_patterns[result['variation']] = error_dist
    
    # Convert to DataFrame for visualization
    error_patterns_df = pd.DataFrame(error_patterns)
    
    # Plot error type distribution across variations
    plt.figure(figsize=(14, 8))
    error_patterns_df.plot(kind='bar')
    plt.title('Error Type Distribution Across Model Variations')
    plt.xlabel('Error Type')
    plt.ylabel('Proportion')
    plt.xticks(rotation=45, ha='right')
    plt.legend(title='Model Variation')
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(f"{output_dir}/ablation_error_types.png")
    plt.close()
    
    return error_patterns_df

def main():
    """Main function to run the analysis."""
    # Load predictions
    predictions_file = 'test_predictions.csv'
    df = load_predictions(predictions_file)
    
    # Create output directory for plots
    output_dir = 'analysis_plots'
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
    
    # Analyze errors
    print("Analyzing errors...")
    df_with_errors = analyze_errors(df)
    
    # Plot error distribution
    print("Plotting error distribution...")
    error_counts = plot_error_distribution(df_with_errors, output_dir)
    print("\nError type distribution:")
    print(error_counts)
    
    # Plot accuracy by different factors
    print("\nPlotting accuracy by various factors...")
    plot_accuracy_by_factor(df_with_errors, 'operation', 'Operation Type', output_dir)
    plot_accuracy_by_factor(df_with_errors, 'problem_length', 'Problem Length', output_dir)
    plot_accuracy_by_factor(df_with_errors, 'solution_length', 'Solution Length', output_dir)
    plot_accuracy_by_factor(df_with_errors, 'max_operand_length', 'Maximum Operand Length', output_dir)
    plot_accuracy_by_factor(df_with_errors, 'has_carry_borrow', 'Has Carry/Borrow', output_dir)
    plot_accuracy_by_factor(df_with_errors, 'has_negative_result', 'Has Negative Result', output_dir)
    
    # Analyze generalization
    print("\nAnalyzing generalization...")
    generalization_results = analyze_generalization(df_with_errors)
    print("\nAccuracy by operand length:")
    print(generalization_results[['max_operand_length', 'accuracy', 'count']])
    
    # Analyze error patterns
    print("\nAnalyzing error patterns...")
    error_patterns = analyze_error_patterns(df_with_errors)
    
    print("\nError types by operation:")
    print(error_patterns['error_by_operation'])
    
    print("\nError types by maximum operand length:")
    print(error_patterns['error_by_length'])
    
    # Analyze digit-level accuracy
    print("\nAnalyzing digit-level accuracy...")
    digit_accuracy = analyze_digit_accuracy(df_with_errors)
    plot_digit_accuracy(digit_accuracy, output_dir)
    
    print("\nDigit accuracy by position:")
    print(digit_accuracy['accuracy_by_position'])
    
    # Run ablation study if checkpoints are available
    if os.path.exists('checkpoints') and os.path.exists('vocab.pkl'):
        print("\nRunning ablation study...")
        ablation_results = run_ablation_study(
            'arithmetic_test.csv', 'vocab.pkl', 'checkpoints'
        )
        
        if ablation_results:
            print("\nAnalyzing ablation results...")
            ablation_analysis = analyze_ablation_results(ablation_results, output_dir)
            print("\nComparison of model configurations:")
            for i, result in enumerate(ablation_results):
                print(f"{result['variation']}: {result['accuracy']:.4f}")
    
    # Save analysis results
    df_with_errors.to_csv(f"{output_dir}/error_analysis.csv", index=False)
    print(f"\nAnalysis complete. Results saved to {output_dir}/")

if __name__ == "__main__":
    main()
