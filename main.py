import os
import argparse
import torch
import pandas as pd
from create_dataset import create_complete_datasets
from transformer_model import ArithmeticTransformer
from train import (
    build_vocab, create_dataloaders, train_model, 
    evaluate, inference, save_checkpoint
)
from analyze import (
    analyze_errors, plot_error_distribution, 
    analyze_generalization, analyze_digit_accuracy, 
    plot_digit_accuracy, plot_accuracy_by_factor
)

def main():
    parser = argparse.ArgumentParser(description='Transformer for Arithmetic Operations')
    parser.add_argument('--mode', type=str, default='train', choices=['train', 'test', 'analyze', 'all'],
                       help='Running mode: train, test, analyze, or all')
    parser.add_argument('--data_dir', type=str, default='.', help='Directory for data files')
    parser.add_argument('--model_dir', type=str, default='checkpoints', help='Directory for model checkpoints')
    parser.add_argument('--output_dir', type=str, default='results', help='Directory for output files')
    parser.add_argument('--batch_size', type=int, default=128, help='Batch size')
    parser.add_argument('--epochs', type=int, default=20, help='Number of training epochs')
    parser.add_argument('--d_model', type=int, default=256, help='Model dimension')
    parser.add_argument('--num_heads', type=int, default=8, help='Number of attention heads')
    parser.add_argument('--num_encoder_layers', type=int, default=4, help='Number of encoder layers')
    parser.add_argument('--num_decoder_layers', type=int, default=4, help='Number of decoder layers')
    parser.add_argument('--d_ff', type=int, default=1024, help='Feed-forward dimension')
    parser.add_argument('--dropout', type=float, default=0.1, help='Dropout rate')
    parser.add_argument('--max_input_len', type=int, default=30, help='Maximum input sequence length')
    parser.add_argument('--max_output_len', type=int, default=20, help='Maximum output sequence length')
    parser.add_argument('--generate_data', action='store_true', help='Generate dataset if not available')
    parser.add_argument('--no_cuda', action='store_true', help='Disable CUDA')
    
    args = parser.parse_args()
    
    # Set device
    device = torch.device('cpu' if args.no_cuda or not torch.cuda.is_available() else 'cuda')
    print(f"Using device: {device}")
    
    # Create directories
    os.makedirs(args.model_dir, exist_ok=True)
    os.makedirs(args.output_dir, exist_ok=True)
    
    # Define file paths
    train_path = os.path.join(args.data_dir, 'arithmetic_train.csv')
    val_path = os.path.join(args.data_dir, 'arithmetic_val.csv')
    test_path = os.path.join(args.data_dir, 'arithmetic_test.csv')
    vocab_path = os.path.join(args.model_dir, 'vocab.pkl')
    
    # Generate dataset if needed
    if args.generate_data or not (os.path.exists(train_path) and os.path.exists(val_path) and os.path.exists(test_path)):
        print("Generating dataset...")
        create_complete_datasets()
    
    # Build or load vocabularies
    if os.path.exists(vocab_path):
        print("Loading vocabularies...")
        with open(vocab_path, 'rb') as f:
            input_vocab, output_vocab = torch.load(f)
    else:
        print("Building vocabularies...")
        input_vocab, output_vocab = build_vocab([train_path, val_path])
        # Save vocabularies
        with open(vocab_path, 'wb') as f:
            torch.save((input_vocab, output_vocab), f)
    
    print(f"Input vocab size: {len(input_vocab)}")
    print(f"Output vocab size: {len(output_vocab)}")
    
    # Initialize model
    model = ArithmeticTransformer(
        input_vocab_size=len(input_vocab),
        output_vocab_size=len(output_vocab),
        d_model=args.d_model,
        num_heads=args.num_heads,
        num_encoder_layers=args.num_encoder_layers,
        num_decoder_layers=args.num_decoder_layers,
        d_ff=args.d_ff,
        max_seq_len=max(args.max_input_len, args.max_output_len),
        dropout=args.dropout,
        pad_idx=input_vocab['<pad>']
    ).to(device)
    
    # Print model architecture
    print(f"\nModel Architecture:")
    print(f"- Input vocab size: {len(input_vocab)}")
    print(f"- Output vocab size: {len(output_vocab)}")
    print(f"- Embedding dimension: {args.d_model}")
    print(f"- Number of attention heads: {args.num_heads}")
    print(f"- Number of encoder layers: {args.num_encoder_layers}")
    print(f"- Number of decoder layers: {args.num_decoder_layers}")
    print(f"- Feed-forward dimension: {args.d_ff}")
    print(f"- Dropout rate: {args.dropout}")
    
    # Define optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)
    
    # Define loss function
    criterion = torch.nn.CrossEntropyLoss(ignore_index=input_vocab['<pad>'], reduction='none')
    
    # Training mode
    if args.mode == 'train' or args.mode == 'all':
        print("\n=== Training Mode ===")
        
        # Create data loaders
        train_loader, val_loader = create_dataloaders(
            train_path, val_path, input_vocab, output_vocab, 
            max_input_len=args.max_input_len, max_output_len=args.max_output_len, 
            batch_size=args.batch_size
        )
        
        # Train model
        metrics = train_model(
            model, train_loader, val_loader, criterion, optimizer,
            num_epochs=args.epochs,
            pad_idx=input_vocab['<pad>'],
            sos_idx=output_vocab['<sos>'],
            eos_idx=output_vocab['<eos>'],
            save_dir=args.model_dir,
            device=device
        )
        
        # Save final model
        final_model_path = os.path.join(args.model_dir, 'model_final.pt')
        
        # Plot training metrics
        import matplotlib.pyplot as plt
        
        # Plot loss
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['train_losses'], label='Train Loss')
        plt.plot(metrics['val_losses'], label='Validation Loss')
        plt.title('Loss over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Loss')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(args.output_dir, 'loss_plot.png'))
        
        # Plot exact match accuracy
        plt.figure(figsize=(10, 6))
        plt.plot(metrics['train_exact_matches'], label='Train Exact Match')
        plt.plot(metrics['val_exact_matches'], label='Validation Exact Match')
        plt.title('Exact Match Accuracy over Epochs')
        plt.xlabel('Epoch')
        plt.ylabel('Accuracy')
        plt.legend()
        plt.grid(True)
        plt.savefig(os.path.join(args.output_dir, 'accuracy_plot.png'))
    
    # Testing mode
    if args.mode == 'test' or args.mode == 'all':
        print("\n=== Testing Mode ===")
        
        # Load best model
        best_model_path = os.path.join(args.model_dir, 'model_best.pt')
        if os.path.exists(best_model_path):
            checkpoint = torch.load(best_model_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"Loaded best model from epoch {checkpoint['epoch']} with "
                 f"validation exact match: {checkpoint['valid_exact_match']:.4f}")
        else:
            print(f"No best model found at {best_model_path}, using current model")
        
        # Create test dataloader
        from torch.utils.data import DataLoader
        from train import ArithmeticDataset
        
        test_dataset = ArithmeticDataset(
            test_path, input_vocab, output_vocab, 
            max_input_len=args.max_input_len, max_output_len=args.max_output_len
        )
        test_loader = DataLoader(test_dataset, batch_size=args.batch_size)
        
        # Evaluate on test set
        test_loss, test_exact_match, test_token_acc, test_perp = evaluate(
            model, test_loader, criterion, input_vocab['<pad>'], output_vocab['<eos>'], device=device
        )
        
        print(f"\nTest Results:")
        print(f"- Loss: {test_loss:.4f}")
        print(f"- Exact Match Accuracy: {test_exact_match:.4f}")
        print(f"- Token Accuracy: {test_token_acc:.4f}")
        print(f"- Perplexity: {test_perp:.4f}")
        
        # Generate predictions for analysis
        problems, actual, predicted = inference(
            model, test_loader, output_vocab['<sos>'], output_vocab['<eos>'], 
            output_vocab, max_output_len=args.max_output_len, device=device
        )
        
        # Save predictions
        predictions_df = pd.DataFrame({
            'problem': problems,
            'actual': actual,
            'predicted': predicted
        })
        predictions_path = os.path.join(args.output_dir, 'test_predictions.csv')
        predictions_df.to_csv(predictions_path, index=False)
        print(f"Predictions saved to {predictions_path}")
    
    # Analysis mode
    if args.mode == 'analyze' or args.mode == 'all':
        print("\n=== Analysis Mode ===")
        
        # Load predictions
        predictions_path = os.path.join(args.output_dir, 'test_predictions.csv')
        if os.path.exists(predictions_path):
            df = pd.read_csv(predictions_path)
        else:
            print(f"No predictions found at {predictions_path}. Run in 'test' mode first.")
            return
        
        # Create analysis directory
        analysis_dir = os.path.join(args.output_dir, 'analysis')
        os.makedirs(analysis_dir, exist_ok=True)
        
        # Import the simplified analysis function
        from simple_analyze import analyze_arithmetic_data
        
        # Run simplified analysis - this handles all the plotting and analysis
        df_with_errors = analyze_arithmetic_data(df, analysis_dir)
        
        # The analysis is complete now, no need for additional calls
        
        # Plot error distribution
        print("Plotting error distribution...")
        error_counts = plot_error_distribution(df_with_errors, analysis_dir)
        print("\nError type distribution:")
        print(error_counts)
        
        # Plot accuracy by different factors
        print("\nPlotting accuracy by various factors...")
        plot_accuracy_by_factor(df_with_errors, 'operation', 'Operation Type', analysis_dir)
        plot_accuracy_by_factor(df_with_errors, 'problem_length', 'Problem Length', analysis_dir)
        plot_accuracy_by_factor(df_with_errors, 'solution_length', 'Solution Length', analysis_dir)
        plot_accuracy_by_factor(df_with_errors, 'max_operand_length', 'Maximum Operand Length', analysis_dir)
        plot_accuracy_by_factor(df_with_errors, 'has_carry_borrow', 'Has Carry/Borrow', analysis_dir)
        plot_accuracy_by_factor(df_with_errors, 'has_negative_result', 'Has Negative Result', analysis_dir)
        
        # Analyze generalization
        print("\nAnalyzing generalization...")
        generalization_results = analyze_generalization(df_with_errors)
        print("\nAccuracy by operand length:")
        print(generalization_results[['max_operand_length', 'accuracy', 'count']])
        
        # Analyze digit-level accuracy
        print("\nAnalyzing digit-level accuracy...")
        digit_accuracy = analyze_digit_accuracy(df_with_errors)
        plot_digit_accuracy(digit_accuracy, analysis_dir)
        
        # Save analysis results
        analysis_path = os.path.join(analysis_dir, 'error_analysis.csv')
        df_with_errors.to_csv(analysis_path, index=False)
        print(f"\nAnalysis complete. Results saved to {analysis_dir}/")
        
        # Generate report summary
        report_path = os.path.join(args.output_dir, 'analysis_summary.txt')
        with open(report_path, 'w') as f:
            f.write("# Arithmetic Transformer Analysis Summary\n\n")
            
            f.write("## Overall Performance\n")
            f.write(f"- Exact Match Accuracy: {df_with_errors['is_correct'].mean():.4f}\n")
            f.write(f"- Total examples: {len(df_with_errors)}\n")
            f.write(f"- Correctly solved: {df_with_errors['is_correct'].sum()}\n\n")
            
            f.write("## Error Analysis\n")
            f.write("Error type distribution:\n")
            for error_type, count in error_counts.items():
                f.write(f"- {error_type}: {count} ({count/len(df_with_errors):.2%})\n")
            f.write("\n")
            
            f.write("## Generalization Analysis\n")
            f.write("Accuracy by maximum operand length:\n")
            for _, row in generalization_results.iterrows():
                f.write(f"- {row['max_operand_length']} digits: {row['accuracy']:.4f} (n={row['count']})\n")
            f.write("\n")
            
            f.write("## Operation Type Analysis\n")
            op_accuracy = df_with_errors.groupby('operation')['is_correct'].agg(['mean', 'count'])
            for op, row in op_accuracy.iterrows():
                f.write(f"- {op}: {row['mean']:.4f} (n={row['count']})\n")
            f.write("\n")
            
            f.write("## Carry/Borrow Analysis\n")
            carry_accuracy = df_with_errors.groupby('has_carry_borrow')['is_correct'].agg(['mean', 'count'])
            for has_carry, row in carry_accuracy.iterrows():
                carry_status = "With" if has_carry else "Without"
                f.write(f"- {carry_status} carry/borrow: {row['mean']:.4f} (n={row['count']})\n")
            
        print(f"Analysis summary saved to {report_path}")

if __name__ == "__main__":
    main()
