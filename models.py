import torch
import torch.nn as nn

class SignLanguageNN(nn.Module):
    """
    Feedforward Neural Network (FNN) for 63-dimensional normalized landmarks.
    """
    def __init__(self, num_classes, input_dim=63):
        super(SignLanguageNN, self).__init__()
        self.input_dim = input_dim
        
        self.network = nn.Sequential(
            nn.Linear(input_dim, 128),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.network(x)

def save_pytorch_model(model, filepath):
    """Saves the PyTorch model state dictionary to the specified path."""
    torch.save(model.state_dict(), filepath)
    print(f"PyTorch model saved to {filepath}")

def load_pytorch_model(num_classes, filepath, device=None):
    """Loads a PyTorch model from the state dictionary, dynamically detecting the input dimension."""
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state_dict = torch.load(filepath, map_location=device)
    input_dim = state_dict['network.0.weight'].shape[1]
        
    model = SignLanguageNN(num_classes=num_classes, input_dim=input_dim)
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    print(f"PyTorch model loaded from {filepath} on device: {device} (input_dim={input_dim})")
    return model
