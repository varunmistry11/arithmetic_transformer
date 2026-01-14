import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import time
from torch.utils.data import DataLoader
from transformer_model import ArithmeticTransformer
from train import ArithmeticDataset, evaluate, inference

def run_ablation_study(data_path, vocab_path, output_dir, device='cuda'):
    """
    Run ablation studies on model dimension and layer count.
    
    Args:
        data_path: Path to test data
        vocab_path: Path to saved vocabularies
        output_dir: Directory to save results
        device: Device to run on
    
    Returns:
        Dictionary with ablation study results
    """
    print("Starting ablation study...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load vocabularies
    with open(vocab_path, 'rb') as f:
        input_vocab, output_vocab = torch.load(f)
    
    print(f"Loaded vocabularies - Input size: {len(input_vocab)}, Output size: {len(output_vocab)}")
    
    # Create test dataset
    test_dataset = ArithmeticDataset(data_path, input_vocab, output_vocab, 
                                    max_input_len=30, max_output_len=20)
    test_loader = DataLoader(test_dataset, batch_size=128)
    
    print(f"Created test dataloader with {len(test_dataset)} examples")
    
    # Loss function
    criterion = nn.CrossEntropyLoss(ignore_index=input_vocab['<pad>'], reduction='none')
    
    # Define model variations
    base_params = {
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
    
    variations = [
        {"name": "base_model", "params": base_params.copy(), "checkpoint": "model_best.pt"},
        {"name": "small_dimension", "params": {**base_params, "d_model": 128, "num_heads": 4, "d_ff": 512}, "checkpoint": "small_dimension.pt"},
        {"name": "large_dimension", "params": {**base_params, "d_model": 512, "num_heads": 16, "d_ff": 2048}, "checkpoint": "large_dimension.pt"},
        {"name": "fewer_layers", "params": {**base_params, "num_encoder_layers": 2, "num_decoder_layers": 2}, "checkpoint": "fewer_layers.pt"},
        {"name": "more_layers", "params": {**base_params, "num_encoder_layers": 6, "num_decoder_layers": 6}, "checkpoint": "more_layers.pt"},
    ]
    
    # Storage for results
    results = {}
    prediction_dfs = {}
    
    for variation in variations:
        print(f"\n{'='*50}")
        print(f"Evaluating {variation['name']}...")
        print(f"Parameters: {str(variation['params'])}")
        
        # Initialize model with variation parameters
        model = ArithmeticTransformer(**variation['params']).to(device)
        
        # Model parameter count
        total_params = sum(p.numel() for p in model.parameters())
        
        # Check if checkpoint exists
        checkpoint_path = os.path.join('checkpoints', variation['checkpoint'])
        if os.path.exists(checkpoint_path):
            print(f"Loading checkpoint from {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            print(f"Warning: No checkpoint found for {variation['name']} at {checkpoint_path}")
            print("Evaluating with randomly initialized weights for demonstration")
        
        # Evaluate on test set
        start_time = time.time()
        test_loss, exact_match, token_acc, perplexity = evaluate(
            model, test_loader, criterion, input_vocab['<pad>'], output_vocab['<eos>'], device=device
        )
        eval_time = time.time() - start_time
        
        # Run inference to get predictions
        problems, actual, predicted = inference(
            model, test_loader, output_vocab['<sos>'], output_vocab['<eos>'], 
            output_vocab, max_output_len=20, device=device
        )
        
        # Create predictions DataFrame
        pred_df = pd.DataFrame({
            'problem': problems,
            'actual': actual,
            'predicted': predicted,
            'is_correct': [a == p for a, p in zip(actual, predicted)]
        })
        prediction_dfs[variation['name']] = pred_df
        
        # Save predictions to CSV
        pred_df.to_csv(os.path.join(output_dir, f"{variation['name']}_predictions.csv"), index=False)
        
        # Calculate accuracy by problem length
        pred_df['problem_length'] = pred_df['problem'].apply(len)
        length_accuracy = pred_df.groupby('problem_length')['is_correct'].mean()
        
        # Store results
        results[variation['name']] = {
            "exact_match": exact_match,
            "token_acc": token_acc,
            "perplexity": perplexity,
            "param_count": total_params,
            "eval_time": eval_time,
            "length_accuracy": length_accuracy
        }
        
        print(f"Results for {variation['name']}:")
        print(f"  Parameter count: {total_params:,}")
        print(f"  Exact Match: {exact_match:.4f}")
        print(f"  Token Accuracy: {token_acc:.4f}")
        print(f"  Perplexity: {perplexity:.4f}")
        print(f"  Evaluation time: {eval_time:.2f} seconds")
    
    # Save results to CSV
    results_df = pd.DataFrame({
        'variation': [v['name'] for v in variations],
        'param_count': [results[v['name']]['param_count'] for v in variations],
        'exact_match': [results[v['name']]['exact_match'] for v in variations],
        'token_acc': [results[v['name']]['token_acc'] for v in variations],
        'perplexity': [results[v['name']]['perplexity'] for v in variations],
        'eval_time': [results[v['name']]['eval_time'] for v in variations]
    })
    
    results_df.to_csv(os.path.join(output_dir, 'ablation_results.csv'), index=False)
    
    # Visualize results
    visualize_ablation_results(results, variations, output_dir)
    
    return results, prediction_dfs

def visualize_ablation_results(results, variations, output_dir):
    """
    Visualize the ablation study results.
    
    Args:
        results: Dictionary with results
        variations: List of model variations
        output_dir: Directory to save plots
    """
    # Plot exact match comparison
    plt.figure(figsize=(12, 6))
    names = [v['name'] for v in variations]
    exact_match = [results[name]['exact_match'] for name in names]
    
    colors = ['#3498db'] * len(names)
    colors[0] = '#e74c3c'  # Highlight base model in red
    
    bars = plt.bar(names, exact_match, color=colors)
    
    plt.title('Exact Match Accuracy Across Model Configurations', fontsize=16)
    plt.xlabel('Model Configuration', fontsize=14)
    plt.ylabel('Exact Match Accuracy', fontsize=14)
    
    # Add value labels on top of bars
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}', ha='center', fontsize=12)
    
    plt.ylim(0, max(exact_match) * 1.2)  # Add space for labels
    plt.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_exact_match.png'))
    plt.close()
    
    # Plot token accuracy
    plt.figure(figsize=(12, 6))
    token_acc = [results[name]['token_acc'] for name in names]
    
    bars = plt.bar(names, token_acc, color=colors)
    
    plt.title('Token Accuracy Across Model Configurations', fontsize=16)
    plt.xlabel('Model Configuration', fontsize=14)
    plt.ylabel('Token Accuracy', fontsize=14)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.4f}', ha='center', fontsize=12)
    
    plt.ylim(0, max(token_acc) * 1.2)
    plt.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_token_acc.png'))
    plt.close()
    
    # Plot perplexity
    plt.figure(figsize=(12, 6))
    perplexity = [results[name]['perplexity'] for name in names]
    
    bars = plt.bar(names, perplexity, color=colors)
    
    plt.title('Perplexity Across Model Configurations', fontsize=16)
    plt.xlabel('Model Configuration', fontsize=14)
    plt.ylabel('Perplexity (lower is better)', fontsize=14)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.4f}', ha='center', fontsize=12)
    
    plt.ylim(0, max(perplexity) * 1.2)
    plt.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_perplexity.png'))
    plt.close()
    
    # Plot parameter count (log scale)
    plt.figure(figsize=(12, 6))
    param_counts = [results[name]['param_count'] for name in names]
    
    bars = plt.bar(names, param_counts, color=colors)
    plt.yscale('log')
    
    plt.title('Parameter Count Across Model Configurations (log scale)', fontsize=16)
    plt.xlabel('Model Configuration', fontsize=14)
    plt.ylabel('Number of Parameters', fontsize=14)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height * 1.1,
                f'{height:,.0f}', ha='center', fontsize=12)
    
    plt.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_param_count.png'))
    plt.close()
    
    # Plot evaluation time
    plt.figure(figsize=(12, 6))
    eval_times = [results[name]['eval_time'] for name in names]
    
    bars = plt.bar(names, eval_times, color=colors)
    
    plt.title('Evaluation Time Across Model Configurations', fontsize=16)
    plt.xlabel('Model Configuration', fontsize=14)
    plt.ylabel('Evaluation Time (seconds)', fontsize=14)
    
    # Add value labels
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height + 0.1,
                f'{height:.2f}s', ha='center', fontsize=12)
    
    plt.ylim(0, max(eval_times) * 1.2)
    plt.grid(axis='y', alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_eval_time.png'))
    plt.close()
    
    # Plot accuracy by problem length for each model
    plt.figure(figsize=(14, 8))
    
    for name in names:
        length_acc = results[name]['length_accuracy']
        plt.plot(length_acc.index, length_acc.values, marker='o', linewidth=2, label=name)
    
    plt.title('Accuracy by Problem Length Across Model Configurations', fontsize=16)
    plt.xlabel('Problem Length (characters)', fontsize=14)
    plt.ylabel('Accuracy', fontsize=14)
    plt.legend(fontsize=12)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_length_accuracy.png'))
    plt.close()
    
    # Create a comparative radar chart
    plot_radar_chart(results, names, output_dir)

def plot_radar_chart(results, names, output_dir):
    """
    Create a radar chart comparing model configurations.
    
    Args:
        results: Dictionary with results
        names: List of model names
        output_dir: Directory to save plots
    """
    # Metrics to include
    metrics = ['exact_match', 'token_acc', 'param_efficiency']
    
    # Prepare data - normalize each metric to [0,1]
    data = {}
    
    # Extract and normalize metrics
    exact_match = [results[name]['exact_match'] for name in names]
    token_acc = [results[name]['token_acc'] for name in names]
    
    # Calculate parameter efficiency (exact match / log of parameter count)
    param_counts = [results[name]['param_count'] for name in names]
    param_efficiency = [em / np.log10(pc) for em, pc in zip(exact_match, param_counts)]
    
    # Normalize to [0,1]
    exact_match_norm = [(x - min(exact_match)) / (max(exact_match) - min(exact_match)) for x in exact_match]
    token_acc_norm = [(x - min(token_acc)) / (max(token_acc) - min(token_acc)) for x in token_acc]
    param_eff_norm = [(x - min(param_efficiency)) / (max(param_efficiency) - min(param_efficiency)) for x in param_efficiency]
    
    # Combine into data dict
    for i, name in enumerate(names):
        data[name] = [exact_match_norm[i], token_acc_norm[i], param_eff_norm[i]]
    
    # Create the radar chart
    angles = np.linspace(0, 2*np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]  # Close the loop
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    # Add metrics labels
    plt.xticks(angles[:-1], ['Exact Match', 'Token Accuracy', 'Parameter Efficiency'], fontsize=12)
    
    # Plot each model
    colors = plt.cm.tab10(np.linspace(0, 1, len(names)))
    for i, name in enumerate(names):
        values = data[name]
        values += values[:1]  # Close the loop
        ax.plot(angles, values, linewidth=2, linestyle='solid', label=name, color=colors[i])
        ax.fill(angles, values, alpha=0.1, color=colors[i])
    
    # Customize chart
    plt.title('Model Performance Comparison', fontsize=16)
    plt.legend(loc='upper right', bbox_to_anchor=(0.1, 0.1), fontsize=12)
    
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_radar_chart.png'))
    plt.close()

    # Create a table summary
    create_summary_table(results, names, output_dir)

def create_summary_table(results, names, output_dir):
    """
    Create a visual table summary of the ablation results.
    
    Args:
        results: Dictionary with results
        names: List of model names
        output_dir: Directory to save plots
    """
    # Create a DataFrame for the table
    data = {
        'Model': names,
        'Parameters': [f"{results[name]['param_count']:,}" for name in names],
        'Exact Match': [f"{results[name]['exact_match']:.4f}" for name in names],
        'Token Accuracy': [f"{results[name]['token_acc']:.4f}" for name in names],
        'Perplexity': [f"{results[name]['perplexity']:.4f}" for name in names],
        'Eval Time (s)': [f"{results[name]['eval_time']:.2f}" for name in names]
    }
    
    table_df = pd.DataFrame(data)
    
    # Create a figure with no axis
    fig, ax = plt.subplots(figsize=(12, len(names) + 1))
    ax.axis('off')
    ax.axis('tight')
    
    # Create table
    table = ax.table(cellText=table_df.values, colLabels=table_df.columns, 
                    loc='center', cellLoc='center')
    
    # Style the table
    table.auto_set_font_size(False)
    table.set_fontsize(12)
    table.scale(1.2, 1.5)
    
    # Highlight the best values in each column
    for col_idx, col in enumerate(table_df.columns[1:], 1):  # Skip the Model column
        if col == 'Perplexity':
            # For perplexity, lower is better
            best_idx = table_df[col].astype(float).idxmin()
        else:
            # For other metrics, higher is better
            try:
                best_idx = table_df[col].astype(float).idxmax()
            except:
                # Skip if can't convert to float (like parameter count)
                continue
        
        # Highlight the cell
        cell = table[best_idx+1, col_idx]  # +1 for header row
        cell.set_facecolor('#a8d08d')  # Light green
    
    plt.title('Ablation Study Results Summary', fontsize=16, pad=20)
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, 'ablation_summary_table.png'))
    plt.close()

def main():
    # Set paths
    data_path = './arithmetic_test.csv'
    vocab_path = './checkpoints/vocab.pkl'
    output_dir = './ablation_results'
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Run ablation study
    results, prediction_dfs = run_ablation_study(data_path, vocab_path, output_dir, device)
    
    print(f"\nAblation study complete. Results saved to {output_dir}/")
    
    # Simple analysis of the results
    variations = list(results.keys())
    print("\nSummary of results:")
    for name in variations:
        print(f"{name}:")
        print(f"  Parameters: {results[name]['param_count']:,}")
        print(f"  Exact Match: {results[name]['exact_match']:.4f}")
        print(f"  Token Accuracy: {results[name]['token_acc']:.4f}")
        print(f"  Perplexity: {results[name]['perplexity']:.4f}")
        print(f"  Evaluation Time: {results[name]['eval_time']:.2f} seconds")
        print()

if __name__ == "__main__":
    main()
