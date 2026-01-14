import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import time
import math
import os
from collections import Counter
from transformer_model import ArithmeticTransformer

class ArithmeticDataset(Dataset):
    """
    Dataset class for loading arithmetic problem examples.
    """
    def __init__(self, data_path, input_vocab, output_vocab, max_input_len=20, max_output_len=20):
        """
        Initialize the dataset.
        
        Args:
            data_path: Path to the CSV file containing problem and solution pairs
            input_vocab: Vocabulary for input sequences
            output_vocab: Vocabulary for output sequences
            max_input_len: Maximum length of input sequence
            max_output_len: Maximum length of output sequence
        """
        self.data = pd.read_csv(data_path)
        self.input_vocab = input_vocab
        self.output_vocab = output_vocab
        self.max_input_len = max_input_len
        self.max_output_len = max_output_len
        
        # Special tokens
        self.PAD_IDX = input_vocab['<pad>']
        self.SOS_IDX = output_vocab['<sos>']
        self.EOS_IDX = output_vocab['<eos>']
    
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        """
        Get a single example from the dataset.
        
        Returns:
            Tuple of (input_tensor, target_tensor, raw_problem, raw_solution)
        """
        problem = self.data.iloc[idx]['problem']
        solution = self.data.iloc[idx]['solution']
        
        # Ensure both problem and solution are strings
        problem = str(problem)
        solution = str(solution)
        
        # Convert strings to tensors of indices
        input_tensor = self.tensorize_input(problem)
        target_tensor = self.tensorize_output(solution)
        
        return input_tensor, target_tensor, problem, solution
    
    def tensorize_input(self, text):
        """
        Convert input string to tensor of indices.
        """
        indices = [self.input_vocab.get(char, self.input_vocab['<unk>']) for char in text]
        indices = indices[:self.max_input_len-1] + [self.input_vocab['<eos>']]
        
        # Pad to maximum length
        padding_length = self.max_input_len - len(indices)
        if padding_length > 0:
            indices += [self.PAD_IDX] * padding_length
            
        return torch.tensor(indices)
    
    def tensorize_output(self, text):
        """
        Convert output string to tensor of indices.
        Include start and end tokens.
        """
        indices = [self.SOS_IDX] + [self.output_vocab.get(char, self.output_vocab['<unk>']) for char in text]
        indices = indices[:self.max_output_len-1] + [self.EOS_IDX]
        
        # Pad to maximum length
        padding_length = self.max_output_len - len(indices)
        if padding_length > 0:
            indices += [self.PAD_IDX] * padding_length
            
        return torch.tensor(indices)

def build_vocab(file_paths, min_freq=1):
    """
    Build vocabularies for input and output.
    
    Args:
        file_paths: List of CSV file paths
        min_freq: Minimum frequency for a token to be included
        
    Returns:
        input_vocab and output_vocab dictionaries
    """
    input_counter = Counter()
    output_counter = Counter()
    
    # Read all files and count character frequencies
    for path in file_paths:
        df = pd.read_csv(path)
        for problem in df['problem']:
            # Ensure problem is treated as a string
            problem_str = str(problem)
            input_counter.update(problem_str)
            
        for solution in df['solution']:
            # Ensure solution is treated as a string
            solution_str = str(solution)
            output_counter.update(solution_str)
    
    # Build input vocabulary
    input_vocab = {
        '<pad>': 0,
        '<unk>': 1,
        '<sos>': 2,
        '<eos>': 3
    }
    i = 4
    for char, count in input_counter.items():
        if count >= min_freq:
            input_vocab[char] = i
            i += 1
    
    # Build output vocabulary
    output_vocab = {
        '<pad>': 0,
        '<unk>': 1,
        '<sos>': 2,
        '<eos>': 3
    }
    i = 4
    for char, count in output_counter.items():
        if count >= min_freq:
            output_vocab[char] = i
            i += 1
    
    return input_vocab, output_vocab

def create_dataloaders(train_path, val_path, input_vocab, output_vocab, 
                       max_input_len=30, max_output_len=20, batch_size=128):
    """
    Create PyTorch DataLoaders for training and validation sets.
    """
    # Create datasets
    train_dataset = ArithmeticDataset(train_path, input_vocab, output_vocab, 
                                      max_input_len, max_output_len)
    val_dataset = ArithmeticDataset(val_path, input_vocab, output_vocab, 
                                   max_input_len, max_output_len)
    
    # Create data loaders
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size)
    
    return train_loader, val_loader

def compute_loss(outputs, targets, criterion, pad_idx):
    """
    Compute the loss ignoring padded values.
    
    Args:
        outputs: Model outputs [batch_size, seq_len, vocab_size]
        targets: Target indices [batch_size, seq_len]
        criterion: Loss function
        pad_idx: Index of padding token
        
    Returns:
        Loss value
    """
    # Create a mask to ignore padded values
    mask = (targets != pad_idx).float()
    
    # Flatten and compute loss only on non-padded tokens
    outputs = outputs.contiguous().view(-1, outputs.size(-1))
    targets = targets.contiguous().view(-1)
    
    loss = criterion(outputs, targets)
    
    # Apply mask to the loss
    mask = mask.contiguous().view(-1)
    loss = (loss * mask).sum() / mask.sum()
    
    return loss

def calculate_exact_match_accuracy(outputs, targets, pad_idx, eos_idx):
    """
    Calculate the exact match accuracy (entire sequence is correct).
    
    Args:
        outputs: Model output probabilities [batch_size, seq_len, vocab_size]
        targets: Target indices [batch_size, seq_len]
        pad_idx: Index of padding token
        eos_idx: Index of end-of-sequence token
        
    Returns:
        Exact match accuracy
    """
    # Get the predicted tokens
    preds = outputs.argmax(dim=-1)
    
    # Create masks for padding and up to EOS token
    pad_mask = (targets != pad_idx)
    
    batch_size = targets.size(0)
    correct = 0
    
    for i in range(batch_size):
        # Find the end of target sequence (first EOS or PAD)
        tgt_len = 0
        for j in range(targets.size(1)):
            if targets[i, j] == eos_idx or targets[i, j] == pad_idx:
                tgt_len = j
                break
        
        # If no EOS found, use the whole sequence
        if tgt_len == 0:
            tgt_len = targets.size(1)
        
        # Check if the sequences match up to the EOS
        pred_seq = preds[i, :tgt_len]
        tgt_seq = targets[i, :tgt_len]
        
        if torch.all(pred_seq == tgt_seq):
            correct += 1
    
    return correct / batch_size

def calculate_token_accuracy(outputs, targets, pad_idx):
    """
    Calculate token-level accuracy, ignoring padded values.
    
    Args:
        outputs: Model output probabilities [batch_size, seq_len, vocab_size]
        targets: Target indices [batch_size, seq_len]
        pad_idx: Index of padding token
        
    Returns:
        Token-level accuracy
    """
    # Get predicted tokens
    preds = outputs.argmax(dim=-1)
    
    # Create mask for non-padded tokens
    mask = (targets != pad_idx)
    
    # Count correct predictions (only for non-padded tokens)
    correct = ((preds == targets) * mask).sum().item()
    total = mask.sum().item()
    
    return correct / total if total > 0 else 0.0

def calculate_perplexity(loss):
    """
    Calculate perplexity from cross-entropy loss.
    
    Args:
        loss: Cross-entropy loss value
        
    Returns:
        Perplexity value
    """
    return math.exp(loss) if loss < 100 else float('inf')  # Prevent overflow

def train_epoch(model, dataloader, optimizer, criterion, pad_idx, eos_idx, clip_grad=1.0, device='cuda'):
    """
    Train for a single epoch.
    
    Args:
        model: The Transformer model
        dataloader: Training data loader
        optimizer: Optimizer
        criterion: Loss function
        pad_idx: Index of padding token
        eos_idx: Index of end-of-sequence token
        clip_grad: Gradient clipping value
        device: Device to run the training on
        
    Returns:
        Average loss, exact match accuracy, token accuracy, and perplexity
    """
    model.train()
    total_loss = 0
    total_exact_match = 0
    total_token_acc = 0
    total_perp = 0
    
    for i, (src, tgt, _, _) in enumerate(dataloader):
        src = src.to(device)
        tgt = tgt.to(device)
        
        # Forward pass - teacher forcing
        # Input to decoder is target without the last token
        # Target for loss is target without the first token (shift by 1)
        decoder_input = tgt[:, :-1]
        target = tgt[:, 1:]
        
        optimizer.zero_grad()
        
        # Forward pass through the model
        output = model(src, decoder_input)
        
        # Calculate loss
        loss = compute_loss(output, target, criterion, pad_idx)
        
        # Backward pass
        loss.backward()
        
        # Gradient clipping to prevent exploding gradients
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip_grad)
        
        # Update parameters
        optimizer.step()
        
        # Calculate metrics
        with torch.no_grad():
            exact_match = calculate_exact_match_accuracy(output, target, pad_idx, eos_idx)
            token_acc = calculate_token_accuracy(output, target, pad_idx)
            perplexity = calculate_perplexity(loss.item())
        
        # Accumulate statistics
        total_loss += loss.item()
        total_exact_match += exact_match
        total_token_acc += token_acc
        total_perp += perplexity
        
        # Print progress
        if (i + 1) % 100 == 0:
            print(f"Batch {i+1}/{len(dataloader)}, Loss: {loss.item():.4f}, "
                  f"Exact Match: {exact_match:.4f}, Token Acc: {token_acc:.4f}, "
                  f"Perplexity: {perplexity:.4f}")
    
    # Calculate averages
    avg_loss = total_loss / len(dataloader)
    avg_exact_match = total_exact_match / len(dataloader)
    avg_token_acc = total_token_acc / len(dataloader)
    avg_perp = total_perp / len(dataloader)
    
    return avg_loss, avg_exact_match, avg_token_acc, avg_perp

def evaluate(model, dataloader, criterion, pad_idx, eos_idx, device='cuda'):
    """
    Evaluate the model on validation or test data.
    
    Args:
        model: The Transformer model
        dataloader: Data loader for evaluation
        criterion: Loss function
        pad_idx: Index of padding token
        eos_idx: Index of end-of-sequence token
        device: Device to run the evaluation on
        
    Returns:
        Average loss, exact match accuracy, token accuracy, and perplexity
    """
    model.eval()
    total_loss = 0
    total_exact_match = 0
    total_token_acc = 0
    total_perp = 0
    
    with torch.no_grad():
        for src, tgt, problems, solutions in dataloader:
            src = src.to(device)
            tgt = tgt.to(device)
            
            # Input to decoder is target without the last token
            # Target for loss is target without the first token (shift by 1)
            decoder_input = tgt[:, :-1]
            target = tgt[:, 1:]
            
            # Forward pass
            output = model(src, decoder_input)
            
            # Calculate loss
            loss = compute_loss(output, target, criterion, pad_idx)
            
            # Calculate metrics
            exact_match = calculate_exact_match_accuracy(output, target, pad_idx, eos_idx)
            token_acc = calculate_token_accuracy(output, target, pad_idx)
            perplexity = calculate_perplexity(loss.item())
            
            # Accumulate statistics
            total_loss += loss.item()
            total_exact_match += exact_match
            total_token_acc += token_acc
            total_perp += perplexity
    
    # Calculate averages
    avg_loss = total_loss / len(dataloader)
    avg_exact_match = total_exact_match / len(dataloader)
    avg_token_acc = total_token_acc / len(dataloader)
    avg_perp = total_perp / len(dataloader)
    
    return avg_loss, avg_exact_match, avg_token_acc, avg_perp

def inference(model, dataloader, sos_idx, eos_idx, max_output_len=20, device='cuda'):
    """
    Run inference and generate predictions.
    
    Args:
        model: The Transformer model
        dataloader: Data loader for inference
        sos_idx: Index of start-of-sequence token
        eos_idx: Index of end-of-sequence token
        max_output_len: Maximum length of output sequence
        device: Device to run the inference on
        
    Returns:
        Lists of problems, actual solutions, and predicted solutions
    """
    model.eval()
    all_problems = []
    all_actual = []
    all_predicted = []
    
    with torch.no_grad():
        for src, tgt, problems, solutions in dataloader:
            src = src.to(device)
            
            # Generate output sequence
            outputs = model.generate(src, max_output_len, sos_idx, eos_idx)
            
            for i in range(len(problems)):
                problem = problems[i]
                actual = solutions[i]
                
                # Convert output tokens to string
                # Skip SOS token and stop at EOS token
                pred_tokens = outputs[i].cpu().tolist()
                
                # Find the end of the sequence (EOS token)
                if eos_idx in pred_tokens:
                    eos_pos = pred_tokens.index(eos_idx)
                    pred_tokens = pred_tokens[1:eos_pos]  # Remove SOS and everything after EOS
                else:
                    pred_tokens = pred_tokens[1:]  # Just remove SOS
                
                # Convert indices to characters and join
                # Implement reverse_vocab mapping
                predicted = ''.join([list(output_vocab.keys())[list(output_vocab.values()).index(idx)] 
                                    for idx in pred_tokens if idx >= 4])  # Skip special tokens
                
                all_problems.append(problem)
                all_actual.append(actual)
                all_predicted.append(predicted)
    
    return all_problems, all_actual, all_predicted

def save_checkpoint(model, optimizer, epoch, valid_exact_match, filename):
    """
    Save model checkpoint.
    
    Args:
        model: The model to save
        optimizer: The optimizer state
        epoch: Current epoch number
        valid_exact_match: Validation exact match accuracy
        filename: Path to save the checkpoint
    """
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'valid_exact_match': valid_exact_match
    }
    
    torch.save(checkpoint, filename)
    print(f"Checkpoint saved to {filename}")

def load_checkpoint(model, optimizer, filename, device):
    """
    Load model checkpoint.
    
    Args:
        model: The model to load into
        optimizer: The optimizer to load into
        filename: Path to the checkpoint
        device: Device to load the model on
        
    Returns:
        epoch and validation exact match from the checkpoint
    """
    checkpoint = torch.load(filename, map_location=device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    
    epoch = checkpoint['epoch']
    valid_exact_match = checkpoint['valid_exact_match']
    
    print(f"Loaded checkpoint from epoch {epoch} with validation exact match: {valid_exact_match:.4f}")
    
    return epoch, valid_exact_match

def train_model(model, train_loader, val_loader, criterion, optimizer, 
               num_epochs, pad_idx, sos_idx, eos_idx, 
               save_dir='checkpoints', device='cuda'):
    """
    Main training loop.
    
    Args:
        model: The Transformer model
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        criterion: Loss function
        optimizer: Optimizer
        num_epochs: Number of epochs to train for
        pad_idx: Index of padding token
        sos_idx: Index of start-of-sequence token
        eos_idx: Index of end-of-sequence token
        save_dir: Directory to save checkpoints
        device: Device to run the training on
        
    Returns:
        Lists of training and validation metrics
    """
    # Create save directory if it doesn't exist
    if not os.path.exists(save_dir):
        os.makedirs(save_dir)
    
    # Track metrics
    train_losses = []
    train_exact_matches = []
    train_token_accs = []
    train_perps = []
    
    val_losses = []
    val_exact_matches = []
    val_token_accs = []
    val_perps = []
    
    best_valid_exact_match = 0.0
    
    # Training loop
    for epoch in range(num_epochs):
        start_time = time.time()
        
        # Train for one epoch
        train_loss, train_exact_match, train_token_acc, train_perp = train_epoch(
            model, train_loader, optimizer, criterion, pad_idx, eos_idx, device=device
        )
        
        # Evaluate on validation set
        val_loss, val_exact_match, val_token_acc, val_perp = evaluate(
            model, val_loader, criterion, pad_idx, eos_idx, device=device
        )
        
        # Save metrics
        train_losses.append(train_loss)
        train_exact_matches.append(train_exact_match)
        train_token_accs.append(train_token_acc)
        train_perps.append(train_perp)
        
        val_losses.append(val_loss)
        val_exact_matches.append(val_exact_match)
        val_token_accs.append(val_token_acc)
        val_perps.append(val_perp)
        
        # Epoch time
        epoch_time = time.time() - start_time
        
        # Print epoch results
        print(f"\nEpoch {epoch+1}/{num_epochs} | Time: {epoch_time:.2f}s")
        print(f"Train - Loss: {train_loss:.4f}, Exact Match: {train_exact_match:.4f}, "
              f"Token Acc: {train_token_acc:.4f}, Perplexity: {train_perp:.4f}")
        print(f"Valid - Loss: {val_loss:.4f}, Exact Match: {val_exact_match:.4f}, "
              f"Token Acc: {val_token_acc:.4f}, Perplexity: {val_perp:.4f}")
        
        # Save checkpoint if validation performance improved
        if val_exact_match > best_valid_exact_match:
            best_valid_exact_match = val_exact_match
            save_checkpoint(
                model, optimizer, epoch+1, val_exact_match,
                f"{save_dir}/model_best.pt"
            )
        
        # Save periodic checkpoint
        if (epoch + 1) % 5 == 0:
            save_checkpoint(
                model, optimizer, epoch+1, val_exact_match,
                f"{save_dir}/model_epoch_{epoch+1}.pt"
            )
    
    # Save final model
    save_checkpoint(
        model, optimizer, num_epochs, val_exact_match,
        f"{save_dir}/model_final.pt"
    )
    
    # Return all metrics
    return {
        'train_losses': train_losses,
        'train_exact_matches': train_exact_matches,
        'train_token_accs': train_token_accs,
        'train_perps': train_perps,
        'val_losses': val_losses,
        'val_exact_matches': val_exact_matches,
        'val_token_accs': val_token_accs,
        'val_perps': val_perps
    }

def main():
    # Define file paths
    train_path = './arithmetic_train.csv'
    val_path = './arithmetic_val.csv'
    test_path = './arithmetic_test.csv'
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Build vocabularies
    print("Building vocabularies...")
    input_vocab, output_vocab = build_vocab([train_path, val_path])
    print(f"Input vocab size: {len(input_vocab)}")
    print(f"Output vocab size: {len(output_vocab)}")
    
    # Create dataloaders
    print("Creating dataloaders...")
    train_loader, val_loader = create_dataloaders(
        train_path, val_path, input_vocab, output_vocab, 
        max_input_len=30, max_output_len=20, batch_size=128
    )
    
    # Initialize model
    print("Initializing model...")
    model = ArithmeticTransformer(
        input_vocab_size=len(input_vocab),
        output_vocab_size=len(output_vocab),
        d_model=256,
        num_heads=8,
        num_encoder_layers=4,
        num_decoder_layers=4,
        d_ff=1024,
        max_seq_len=100,
        dropout=0.1,
        pad_idx=input_vocab['<pad>']
    ).to(device)
    
    # Define loss function and optimizer
    criterion = nn.CrossEntropyLoss(ignore_index=input_vocab['<pad>'], reduction='none')
    optimizer = optim.Adam(model.parameters(), lr=0.0001, betas=(0.9, 0.98), eps=1e-9)
    
    # Training
    print("Starting training...")
    metrics = train_model(
        model, train_loader, val_loader, criterion, optimizer,
        num_epochs=20,
        pad_idx=input_vocab['<pad>'],
        sos_idx=output_vocab['<sos>'],
        eos_idx=output_vocab['<eos>'],
        save_dir='checkpoints',
        device=device
    )
    
    # Load the best model for testing
    test_model = ArithmeticTransformer(
        input_vocab_size=len(input_vocab),
        output_vocab_size=len(output_vocab),
        d_model=256,
        num_heads=8,
        num_encoder_layers=4,
        num_decoder_layers=4,
        d_ff=1024,
        max_seq_len=100,
        dropout=0.1,
        pad_idx=input_vocab['<pad>']
    ).to(device)
    
    # Load best checkpoint
    load_checkpoint(test_model, optimizer, 'checkpoints/model_best.pt', device)
    
    # Create test dataloader
    test_dataset = ArithmeticDataset(test_path, input_vocab, output_vocab, 
                                    max_input_len=30, max_output_len=20)
    test_loader = DataLoader(test_dataset, batch_size=128)
    
    # Evaluate on test set
    print("\nEvaluating on test set...")
    test_loss, test_exact_match, test_token_acc, test_perp = evaluate(
        test_model, test_loader, criterion, input_vocab['<pad>'], output_vocab['<eos>'], device=device
    )
    
    print(f"Test - Loss: {test_loss:.4f}, Exact Match: {test_exact_match:.4f}, "
          f"Token Acc: {test_token_acc:.4f}, Perplexity: {test_perp:.4f}")
    
    # Generate predictions for analysis
    print("\nGenerating predictions for analysis...")
    problems, actual, predicted = inference(
        test_model, test_loader, output_vocab['<sos>'], output_vocab['<eos>'], 
        max_output_len=20, device=device
    )
    
    # Save predictions
    predictions_df = pd.DataFrame({
        'problem': problems,
        'actual': actual,
        'predicted': predicted
    })
    predictions_df.to_csv('test_predictions.csv', index=False)
    print("Predictions saved to test_predictions.csv")

if __name__ == "__main__":
    main()