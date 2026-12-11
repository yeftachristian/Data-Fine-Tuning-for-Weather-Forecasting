"""
Architectures from v1/v2, unchanged except for the output layer: each model emits
(batch, horizon, n_targets + 1). Channels [:n_targets] are the regression targets
(temperature, humidity, log1p rain — all scaled); the last channel is the rain/no-rain
logit (trained with BCE).
"""

import math

import torch
import torch.nn as nn

import config as C


def n_outputs(n_targets):
    return n_targets + (1 if C.RAIN_HEAD else 0)


class WeatherLSTM(nn.Module):
    def __init__(self, n_features, n_out, hidden_size=128, num_layers=2,
                 dropout=0.2, horizon=7):
        super().__init__()
        self.horizon, self.n_out = horizon, n_out
        self.lstm = nn.LSTM(n_features, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, horizon * n_out)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out).view(-1, self.horizon, self.n_out)


class WeatherCNNLSTM(nn.Module):
    def __init__(self, n_features, n_out, hidden_size=128, num_layers=2,
                 dropout=0.2, horizon=7, cnn_filters=64, kernel_size=3):
        super().__init__()
        self.horizon, self.n_out = horizon, n_out
        self.conv1 = nn.Conv1d(n_features, cnn_filters, kernel_size, padding=kernel_size // 2)
        self.conv2 = nn.Conv1d(cnn_filters, cnn_filters, kernel_size, padding=kernel_size // 2)
        self.bn1 = nn.BatchNorm1d(cnn_filters)
        self.bn2 = nn.BatchNorm1d(cnn_filters)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool1d(2)
        self.lstm = nn.LSTM(cnn_filters, hidden_size, num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(hidden_size, horizon * n_out)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.relu(self.bn2(self.conv2(x)))
        x = self.pool(x)
        x = x.permute(0, 2, 1)
        out, _ = self.lstm(x)
        out = self.dropout(out[:, -1, :])
        return self.fc(out).view(-1, self.horizon, self.n_out)


class PositionalEncoding(nn.Module):
    def __init__(self, d_model, max_len=5000, dropout=0.1):
        super().__init__()
        self.dropout = nn.Dropout(dropout)
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x):
        return self.dropout(x + self.pe[:, :x.size(1), :])


class WeatherTransformer(nn.Module):
    def __init__(self, n_features, n_out, d_model=128, nhead=8, num_layers=3,
                 dim_ff=256, dropout=0.2, horizon=7):
        super().__init__()
        self.horizon, self.n_out = horizon, n_out
        self.input_proj = nn.Linear(n_features, d_model)
        self.pos_enc = PositionalEncoding(d_model, dropout=dropout)
        layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead,
                                           dim_feedforward=dim_ff, dropout=dropout,
                                           batch_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(d_model, horizon * n_out)

    def forward(self, x):
        x = self.pos_enc(self.input_proj(x))
        x = self.encoder(x)
        x = self.dropout(x[:, -1, :])
        return self.fc(x).view(-1, self.horizon, self.n_out)


class LinearSkip(nn.Module):
    """LSTNet-style highway: output = linear(flattened window) + backbone(window).

    The backbone's output layer is zero-initialized, so at the start of training the
    model IS a linear (Ridge-like) forecaster; the neural part only has to learn the
    non-linear correction. Works unchanged with FedAvg (plain state_dict).
    """

    def __init__(self, backbone, n_features, seq_len, horizon, n_out):
        super().__init__()
        self.backbone = backbone
        self.linear = nn.Linear(seq_len * n_features, horizon * n_out)
        self.horizon, self.n_out = horizon, n_out
        nn.init.zeros_(backbone.fc.weight)
        nn.init.zeros_(backbone.fc.bias)

    def forward(self, x):
        lin = self.linear(x.reshape(x.size(0), -1)).view(-1, self.horizon, self.n_out)
        return lin + self.backbone(x)


def spec_tag(spec):
    """Short, file-name-safe identifier of a model spec."""
    return (f"{spec['model_type']}{'-skip' if spec.get('linear_skip') else ''}"
            f"_h{spec['hidden']}_wd{spec['weight_decay']:g}")


def create_model(spec, n_features, n_targets):
    """spec: {'model_type', 'hidden', 'weight_decay', 'linear_skip'} (weight decay is
    used by the optimizer, not here)."""
    n_out = n_outputs(n_targets)
    mt, hidden = spec["model_type"], spec["hidden"]
    if mt == "lstm":
        m = WeatherLSTM(n_features, n_out, hidden, C.NUM_LAYERS, C.DROPOUT, C.FORECAST_HORIZON)
    elif mt == "cnn_lstm":
        m = WeatherCNNLSTM(n_features, n_out, hidden, C.NUM_LAYERS, C.DROPOUT, C.FORECAST_HORIZON)
    elif mt == "transformer":
        m = WeatherTransformer(n_features, n_out, d_model=hidden, dropout=C.DROPOUT,
                               horizon=C.FORECAST_HORIZON)
    else:
        raise ValueError(f"Unknown model: {mt}")
    if spec.get("linear_skip"):
        m = LinearSkip(m, n_features, C.SEQUENCE_LENGTH, C.FORECAST_HORIZON, n_out)
    return m
