"""
Bidirectional LSTM for fatigue stage classification.
Input:  (batch, seq_len, n_features)
Output: (batch, 3)  — logits for [Alert, EarlyFatigue, SevereFatigue]
"""
import torch
import torch.nn as nn


class FatigueLSTM(nn.Module):
    def __init__(self, input_size: int, hidden_size: int = 64,
                 num_layers: int = 2, output_size: int = 3,
                 dropout: float = 0.3):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
            bidirectional=True,
        )
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size * 2, output_size)  # *2 for bidirectional

    def forward(self, x: torch.Tensor):
        """
        Returns:
            logits: (batch, output_size)
            hidden: last hidden state for confidence extraction
        """
        out, (h_n, _) = self.lstm(x)
        last = out[:, -1, :]              # take last timestep
        last = self.dropout(last)
        logits = self.fc(last)
        return logits, h_n
