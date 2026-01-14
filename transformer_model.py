import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np

class PositionalEncoding(nn.Module):
    """
    Implements the positional encoding as described in "Attention is All You Need".
    This adds positional information to the input embeddings.
    """
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        """
        Initialize the positional encoding.
        
        Args:
            d_model: The embedding dimension
            max_len: Maximum sequence length to pre-compute
            dropout: Dropout probability
        """
        super(PositionalEncoding, self).__init__()
        self.dropout = nn.Dropout(p=dropout)

        # Pre-compute positional encodings
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        
        # Apply sine to even indices
        pe[:, 0::2] = torch.sin(position * div_term)
        # Apply cosine to odd indices
        pe[:, 1::2] = torch.cos(position * div_term)
        
        # Add batch dimension and register as buffer (won't be trained)
        pe = pe.unsqueeze(0)
        self.register_buffer('pe', pe)

    def forward(self, x):
        """
        Add positional encoding to input embeddings.
        
        Args:
            x: Input embeddings [batch_size, seq_len, d_model]
            
        Returns:
            Output with positional encoding added [batch_size, seq_len, d_model]
        """
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)

class MultiHeadAttention(nn.Module):
    """
    Multi-Head Attention module as described in "Attention is All You Need".
    """
    def __init__(self, d_model, num_heads, dropout=0.1):
        """
        Initialize the multi-head attention mechanism.
        
        Args:
            d_model: The embedding dimension
            num_heads: Number of attention heads
            dropout: Dropout probability
        """
        super(MultiHeadAttention, self).__init__()
        
        # Ensure d_model is divisible by num_heads
        assert d_model % num_heads == 0, "d_model must be divisible by num_heads"
        
        self.d_model = d_model
        self.num_heads = num_heads
        self.d_k = d_model // num_heads  # Dimension per head
        
        # Linear projections for Q, K, V, and output
        self.W_q = nn.Linear(d_model, d_model)
        self.W_k = nn.Linear(d_model, d_model)
        self.W_v = nn.Linear(d_model, d_model)
        self.W_o = nn.Linear(d_model, d_model)
        
        self.dropout = nn.Dropout(dropout)
        
    def split_heads(self, x):
        """
        Split the last dimension into (num_heads, d_k)
        """
        batch_size, seq_len, _ = x.size()
        return x.view(batch_size, seq_len, self.num_heads, self.d_k).transpose(1, 2)
    
    def combine_heads(self, x):
        """
        Combine the heads back into original shape
        """
        batch_size, _, seq_len, _ = x.size()
        return x.transpose(1, 2).contiguous().view(batch_size, seq_len, self.d_model)
    
    def scaled_dot_product_attention(self, Q, K, V, mask=None):
        """
        Compute scaled dot-product attention.
        
        Args:
            Q: Query matrix [batch, heads, seq_len_q, d_k]
            K: Key matrix [batch, heads, seq_len_k, d_k]
            V: Value matrix [batch, heads, seq_len_v, d_k]
            mask: Optional mask [batch, 1, seq_len_q, seq_len_k]
            
        Returns:
            Output and attention weights
        """
        # Scale dot product by sqrt(d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) / math.sqrt(self.d_k)
        
        # Apply mask to scores if provided
        if mask is not None:
            scores = scores.masked_fill(mask == 0, -1e9)
        
        # Apply softmax to get attention weights
        attention_weights = F.softmax(scores, dim=-1)
        attention_weights = self.dropout(attention_weights)
        
        # Apply attention weights to values
        output = torch.matmul(attention_weights, V)
        
        return output, attention_weights
    
    def forward(self, query, key, value, mask=None):
        """
        Multi-head attention forward pass.
        
        Args:
            query: Query tensor [batch_size, seq_len_q, d_model]
            key: Key tensor [batch_size, seq_len_k, d_model]
            value: Value tensor [batch_size, seq_len_v, d_model]
            mask: Optional attention mask [batch_size, 1, seq_len_q, seq_len_k]
            
        Returns:
            Output tensor after multi-head attention [batch_size, seq_len_q, d_model]
        """
        batch_size = query.size(0)
        
        # Linear projections
        Q = self.W_q(query)
        K = self.W_k(key)
        V = self.W_v(value)
        
        # Split heads
        Q = self.split_heads(Q)  # [batch, heads, seq_len_q, d_k]
        K = self.split_heads(K)  # [batch, heads, seq_len_k, d_k]
        V = self.split_heads(V)  # [batch, heads, seq_len_v, d_k]
        
        # Apply scaled dot-product attention
        attn_output, _ = self.scaled_dot_product_attention(Q, K, V, mask)
        
        # Combine heads
        output = self.combine_heads(attn_output)  # [batch, seq_len_q, d_model]
        
        # Final linear projection
        output = self.W_o(output)
        
        return output

class PositionwiseFeedForward(nn.Module):
    """
    Position-wise Feed-Forward Network as described in the paper.
    """
    def __init__(self, d_model, d_ff, dropout=0.1):
        """
        Initialize the Feed-Forward Network.
        
        Args:
            d_model: The embedding dimension
            d_ff: The hidden layer dimension
            dropout: Dropout probability
        """
        super(PositionwiseFeedForward, self).__init__()
        self.w_1 = nn.Linear(d_model, d_ff)
        self.w_2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, x):
        """
        Forward pass of the Feed-Forward Network.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            
        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        return self.w_2(self.dropout(F.relu(self.w_1(x))))

class EncoderLayer(nn.Module):
    """
    Single layer of the Transformer encoder.
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize the encoder layer.
        
        Args:
            d_model: The embedding dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward network hidden layer dimension
            dropout: Dropout probability
        """
        super(EncoderLayer, self).__init__()
        
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        
    def forward(self, x, mask=None):
        """
        Forward pass of the encoder layer.
        
        Args:
            x: Input tensor [batch_size, seq_len, d_model]
            mask: Optional attention mask
            
        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        # Multi-head self-attention with residual connection and layer norm
        attn_output = self.self_attn(x, x, x, mask)
        x = self.norm1(x + self.dropout1(attn_output))
        
        # Position-wise feed-forward with residual connection and layer norm
        ff_output = self.feed_forward(x)
        x = self.norm2(x + self.dropout2(ff_output))
        
        return x

class DecoderLayer(nn.Module):
    """
    Single layer of the Transformer decoder.
    """
    def __init__(self, d_model, num_heads, d_ff, dropout=0.1):
        """
        Initialize the decoder layer.
        
        Args:
            d_model: The embedding dimension
            num_heads: Number of attention heads
            d_ff: Feed-forward network hidden layer dimension
            dropout: Dropout probability
        """
        super(DecoderLayer, self).__init__()
        
        # Self-attention and cross-attention
        self.self_attn = MultiHeadAttention(d_model, num_heads, dropout)
        self.cross_attn = MultiHeadAttention(d_model, num_heads, dropout)
        
        # Feed-forward network
        self.feed_forward = PositionwiseFeedForward(d_model, d_ff, dropout)
        
        # Layer normalization
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.norm3 = nn.LayerNorm(d_model)
        
        # Dropout
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.dropout3 = nn.Dropout(dropout)
        
    def forward(self, x, enc_output, tgt_mask=None, src_mask=None):
        """
        Forward pass of the decoder layer.
        
        Args:
            x: Input tensor [batch_size, tgt_seq_len, d_model]
            enc_output: Encoder output [batch_size, src_seq_len, d_model]
            tgt_mask: Mask for self-attention
            src_mask: Mask for cross-attention
            
        Returns:
            Output tensor [batch_size, tgt_seq_len, d_model]
        """
        # Self-attention with residual connection and layer norm
        self_attn_output = self.self_attn(x, x, x, tgt_mask)
        x = self.norm1(x + self.dropout1(self_attn_output))
        
        # Cross-attention with encoder output, residual connection and layer norm
        cross_attn_output = self.cross_attn(x, enc_output, enc_output, src_mask)
        x = self.norm2(x + self.dropout2(cross_attn_output))
        
        # Position-wise feed-forward with residual connection and layer norm
        ff_output = self.feed_forward(x)
        x = self.norm3(x + self.dropout3(ff_output))
        
        return x

class Encoder(nn.Module):
    """
    The complete encoder of the Transformer model.
    """
    def __init__(self, input_vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout=0.1):
        """
        Initialize the encoder.
        
        Args:
            input_vocab_size: Size of the input vocabulary
            d_model: The embedding dimension
            num_layers: Number of encoder layers to stack
            num_heads: Number of attention heads
            d_ff: Feed-forward network hidden layer dimension
            max_seq_len: Maximum sequence length for positional encoding
            dropout: Dropout probability
        """
        super(Encoder, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(input_vocab_size, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Stack of encoder layers
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
        
    def forward(self, x, mask=None):
        """
        Forward pass of the encoder.
        
        Args:
            x: Input tensor [batch_size, seq_len]
            mask: Optional attention mask
            
        Returns:
            Output tensor [batch_size, seq_len, d_model]
        """
        # Apply embedding and positional encoding
        x = self.embedding(x)  # [batch_size, seq_len, d_model]
        x = self.positional_encoding(x)
        
        # Process through each encoder layer
        for layer in self.layers:
            x = layer(x, mask)
        
        # Apply final layer normalization
        x = self.norm(x)
        
        return x

class Decoder(nn.Module):
    """
    The complete decoder of the Transformer model.
    """
    def __init__(self, output_vocab_size, d_model, num_layers, num_heads, d_ff, max_seq_len, dropout=0.1):
        """
        Initialize the decoder.
        
        Args:
            output_vocab_size: Size of the output vocabulary
            d_model: The embedding dimension
            num_layers: Number of decoder layers to stack
            num_heads: Number of attention heads
            d_ff: Feed-forward network hidden layer dimension
            max_seq_len: Maximum sequence length for positional encoding
            dropout: Dropout probability
        """
        super(Decoder, self).__init__()
        
        # Embedding layer
        self.embedding = nn.Embedding(output_vocab_size, d_model)
        
        # Positional encoding
        self.positional_encoding = PositionalEncoding(d_model, max_seq_len, dropout)
        
        # Stack of decoder layers
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, num_heads, d_ff, dropout)
            for _ in range(num_layers)
        ])
        
        # Layer normalization
        self.norm = nn.LayerNorm(d_model)
        
        # Output projection
        self.output_projection = nn.Linear(d_model, output_vocab_size)
        
    def forward(self, x, enc_output, tgt_mask=None, src_mask=None):
        """
        Forward pass of the decoder.
        
        Args:
            x: Input tensor [batch_size, tgt_seq_len]
            enc_output: Encoder output [batch_size, src_seq_len, d_model]
            tgt_mask: Mask for decoder self-attention (usually triangular)
            src_mask: Mask for encoder-decoder attention
            
        Returns:
            Output probabilities [batch_size, tgt_seq_len, output_vocab_size]
        """
        # Apply embedding and positional encoding
        x = self.embedding(x)  # [batch_size, tgt_seq_len, d_model]
        x = self.positional_encoding(x)
        
        # Process through each decoder layer
        for layer in self.layers:
            x = layer(x, enc_output, tgt_mask, src_mask)
        
        # Apply final layer normalization
        x = self.norm(x)
        
        # Project to vocabulary space
        output = self.output_projection(x)
        
        return output

class ArithmeticTransformer(nn.Module):
    """
    Complete Transformer model for arithmetic operations.
    """
    def __init__(self, input_vocab_size, output_vocab_size, 
                 d_model=512, num_heads=8, num_encoder_layers=6, 
                 num_decoder_layers=6, d_ff=2048, max_seq_len=100, 
                 dropout=0.1, pad_idx=0):
        """
        Initialize the Transformer model.
        
        Args:
            input_vocab_size: Size of the input vocabulary
            output_vocab_size: Size of the output vocabulary
            d_model: The embedding dimension
            num_heads: Number of attention heads
            num_encoder_layers: Number of encoder layers
            num_decoder_layers: Number of decoder layers
            d_ff: Feed-forward network hidden layer dimension
            max_seq_len: Maximum sequence length for positional encoding
            dropout: Dropout probability
            pad_idx: Index of the padding token in vocabularies
        """
        super(ArithmeticTransformer, self).__init__()
        
        self.pad_idx = pad_idx
        self.d_model = d_model
        
        # Encoder and decoder
        self.encoder = Encoder(
            input_vocab_size, d_model, num_encoder_layers, 
            num_heads, d_ff, max_seq_len, dropout
        )
        
        self.decoder = Decoder(
            output_vocab_size, d_model, num_decoder_layers, 
            num_heads, d_ff, max_seq_len, dropout
        )
        
    def create_masks(self, src, tgt):
        """
        Create padding and sequence masks for training.
        
        Args:
            src: Source sequences [batch_size, src_seq_len]
            tgt: Target sequences [batch_size, tgt_seq_len]
            
        Returns:
            Source mask and target mask
        """
        # Create padding mask for source
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, src_len]
        
        # Create padding mask for target
        tgt_pad_mask = (tgt != self.pad_idx).unsqueeze(1).unsqueeze(2)  # [batch, 1, 1, tgt_len]
        
        # Create look-ahead mask for target (upper triangular with zeros)
        tgt_len = tgt.size(1)
        tgt_sub_mask = torch.tril(torch.ones((tgt_len, tgt_len), device=tgt.device)).bool()
        tgt_sub_mask = tgt_sub_mask.unsqueeze(0).unsqueeze(1)  # [1, 1, tgt_len, tgt_len]
        
        # Combine padding and look-ahead masks
        tgt_mask = tgt_pad_mask & tgt_sub_mask  # [batch, 1, tgt_len, tgt_len]
        
        return src_mask, tgt_mask
        
    def forward(self, src, tgt):
        """
        Forward pass of the Transformer model.
        
        Args:
            src: Source sequences [batch_size, src_seq_len]
            tgt: Target sequences [batch_size, tgt_seq_len]
            
        Returns:
            Output probabilities [batch_size, tgt_seq_len, output_vocab_size]
        """
        # Create masks
        src_mask, tgt_mask = self.create_masks(src, tgt)
        
        # Encode input
        enc_output = self.encoder(src, src_mask)
        
        # Decode and project to vocabulary
        output = self.decoder(tgt, enc_output, tgt_mask, src_mask)
        
        return output
    
    def generate(self, src, max_len, start_symbol, end_symbol=None):
        """
        Generate output sequence using greedy decoding.
        
        Args:
            src: Source sequence [batch_size, src_seq_len]
            max_len: Maximum length of the generated sequence
            start_symbol: Index of the start token
            end_symbol: Index of the end token (optional)
            
        Returns:
            Generated sequence [batch_size, tgt_seq_len]
        """
        batch_size = src.size(0)
        
        # Create source mask
        src_mask = (src != self.pad_idx).unsqueeze(1).unsqueeze(2)
        
        # Encode the source sequence
        enc_output = self.encoder(src, src_mask)
        
        # Initialize decoder input with start token
        ys = torch.ones(batch_size, 1).fill_(start_symbol).long().to(src.device)
        
        for i in range(max_len - 1):
            # Create target mask
            tgt_mask = torch.nn.Transformer.generate_square_subsequent_mask(
                ys.size(1)
            ).to(src.device)
            
            # Decode one step
            out = self.decoder(ys, enc_output, tgt_mask, src_mask)
            
            # Get the next token
            prob = out[:, -1]
            _, next_word = torch.max(prob, dim=-1)
            next_word = next_word.unsqueeze(1)
            
            # Concatenate with output sequence
            ys = torch.cat([ys, next_word], dim=1)
            
            # If all sequences have end_symbol, stop
            if end_symbol is not None and (next_word == end_symbol).all():
                break
        
        return ys
