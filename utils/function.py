import torch as tc
import torch.nn as nn
    
class Rede(nn.Module):
    def __init__(self, neuronio, activation, input_=1, output_=1, dropout_prob=0.0):
        super().__init__()
        self.neuronio = neuronio
        self.output = output_
        self.dropout_prob = dropout_prob
        
        # Input layer
        self.hidden_layers = nn.ModuleList([nn.Linear(input_, neuronio[0])])
        # Hidden layers
        self.hidden_layers.extend([nn.Linear(neuronio[_], neuronio[_+1]) for _ in range(len(self.neuronio)-1)])
        # Output layer
        self.output_layer = nn.Linear(neuronio[-1], output_)
        
        # Função de ativação
        self.activation_ = activation
        
        # Dropout
        self.dropouts = nn.ModuleList([nn.Dropout(dropout_prob) for _ in range(len(self.neuronio))])
            
    def forward(self, x):
        for layer, activation, dropout in zip(self.hidden_layers, self.activation_, self.dropouts):
            x = activation(layer(x))
            x = dropout(x)
        x = self.output_layer(x)
        return x

class QuantileLoss(nn.Module):
    def __init__(self, alpha=0.80):
        super().__init__()
        self.alpha = alpha

    def forward(self, y_pred, y_true):
        errors = y_true - y_pred
        loss = tc.maximum(self.alpha * errors, (self.alpha - 1.0) * errors)
        return loss.mean()