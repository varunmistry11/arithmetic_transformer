import os
import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd
import time
from torch.utils.data import DataLoader
from transformer_model import ArithmeticTransformer
from train import (
    ArithmeticDataset, create_dataloaders, train_model,
    build_vocab, evaluate
)

def train_model_variations(train_path, val_path, vocab_path, output_dir, device='cuda'):
    """
    Train different model variations for the ablation study.
    
    Args:
        train_path: Path to training data
        val_path: Path to validation data
        vocab_path: Path to save/load vocabulary
        output_dir: Directory to save model checkpoints
        device: Device to run on
    """
    print("Starting training of model variations...")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Load or build vocabularies
    if os.path.exists(vocab_path):
        print(f"Loading vocabularies from {vocab_path}")
        with open(vocab_path, 'rb') as f:
            input_vocab, output_vocab = torch.load(f)
    else:
        print("Building vocabularies...")
        input_vocab, output_vocab = build_vocab([train_path, val_path])
        os.makedirs(os.path.dirname(vocab_path), exist_ok=True)
        with open(vocab_path, 'wb') as f:
            torch.save((input_vocab, output_vocab), f)
    
    print(f"Loaded vocabularies - Input size: {len(input_vocab)}, Output size: {len(output_vocab)}")
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        train_path, val_path, input_vocab, output_vocab, 
        max_input_len=30, max_output_len=20, batch_size=128
    )
    
    # Base model parameters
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
    
    # Define model variations
    variations = [
        {"name": "base_model", "params": base_params.copy(), "epochs": 15},
        {"name": "small_dimension", "params": {**base_params, "d_model": 128, "num_heads": 4, "d_ff": 512}, "epochs": 15},
        {"name": "large_dimension", "params": {**base_params, "d_model": 512, "num_heads": 16, "d_ff": 2048}, "epochs": 15},
        {"name": "fewer_layers", "params": {**base_params, "num_encoder_layers": 2, "num_decoder_layers": 2}, "epochs": 15},
        {"name": "more_layers", "params": {**base_params, "num_encoder_layers": 6, "num_decoder_layers": 6}, "epochs": 15},
    ]
    
    # Define loss function
    criterion = nn.CrossEntropyLoss(ignore_index=input_vocab['<pad>'], reduction='none')
    
    # Train each variation
    results = {}
    
    for variation in variations:
        print(f"\n{'='*50}")
        print(f"Training {variation['name']}...")
        print(f"Parameters: {str(variation['params'])}")
        
        # Initialize model with variation parameters
        model = ArithmeticTransformer(**variation['params']).to(device)
        
        # Count parameters
        total_params = sum(p.numel() for p in model.parameters())
        print(f"Total parameters: {total_params:,}")
        
        # Define optimizer - use lower learning rate for larger models
        lr = 0.0001
        if variation['name'] == 'large_dimension' or variation['name'] == 'more_layers':
            lr = 0.00005
        
        optimizer = optim.Adam(model.parameters(), lr=lr, betas=(0.9, 0.98), eps=1e-9)
        
        # Set up checkpoint path
        checkpoint_dir = os.path.join(output_dir, variation['name'])
        os.makedirs(checkpoint_dir, exist_ok=True)
        
        # Train the model
        start_time = time.time()
        metrics = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            num_epochs=variation['epochs'],
            pad_idx=input_vocab['<pad>'],
            sos_idx=output_vocab['<sos>'],
            eos_idx=output_vocab['<eos>'],
            save_dir=checkpoint_dir,
            device=device
        )
        training_time = time.time() - start_time
        
        # Save final model
        checkpoint_path = os.path.join(output_dir, f"{variation['name']}.pt")
        checkpoint = {
            'model_state_dict': model.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'epoch': variation['epochs'],
            'valid_exact_match': metrics['val_exact_matches'][-1],
            'params': variation['params']
        }
        torch.save(checkpoint, checkpoint_path)
        
        # Store results
        results[variation['name']] = {
            'param_count': total_params,
            'training_time': training_time,
            'final_train_loss': metrics['train_losses'][-1],
            'final_val_loss': metrics['val_losses'][-1],
            'final_train_exact_match': metrics['train_exact_matches'][-1],
            'final_val_exact_match': metrics['val_exact_matches'][-1],
            'metrics': metrics
        }
        
        print(f"Training completed for {variation['name']} in {training_time/60:.2f} minutes")
        print(f"Final validation exact match: {metrics['val_exact_matches'][-1]:.4f}")
        print(f"Model saved to {checkpoint_path}")
    
    # Save training results summary
    results_df = pd.DataFrame({
        'variation': [v['name'] for v in variations],
        'param_count': [results[v['name']]['param_count'] for v in variations],
        'training_time_minutes': [results[v['name']]['training_time']/60 for v in variations],
        'final_train_loss': [results[v['name']]['final_train_loss'] for v in variations],
        'final_val_loss': [results[v['name']]['final_val_loss'] for v in variations],
        'final_train_exact_match': [results[v['name']]['final_train_exact_match'] for v in variations],
        'final_val_exact_match': [results[v['name']]['final_val_exact_match'] for v in variations],
    })
    
    results_df.to_csv(os.path.join(output_dir, 'training_results.csv'), index=False)
    print(f"\nTraining results saved to {os.path.join(output_dir, 'training_results.csv')}")
    
    return results

def main():
    # Set paths
    train_path = './arithmetic_train.csv'
    val_path = './arithmetic_val.csv'
    vocab_path = './checkpoints/vocab.pkl'
    output_dir = './model_variations'
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Train model variations
    results = train_model_variations(train_path, val_path, vocab_path, output_dir, device)
    
    print("\nTraining of all model variations completed!")
    
    # Print summary
    print("\nSummary of results:")
    for name, result in results.items():
        print(f"{name}:")
        print(f"  Parameters: {result['param_count']:,}")
        print(f"  Training time: {result['training_time']/60:.2f} minutes")
        print(f"  Final train loss: {result['final_train_loss']:.4f}")
        print(f"  Final validation loss: {result['final_val_loss']:.4f}")
        print(f"  Final train exact match: {result['final_train_exact_match']:.4f}")
        print(f"  Final validation exact match: {result['final_val_exact_match']:.4f}")
        print()

if __name__ == "__main__":
    main()
