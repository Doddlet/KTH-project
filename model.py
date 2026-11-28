import torch
from torch import nn

class CNNframe(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(6, 16, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.conv2 = nn.Conv2d(16, 32, kernel_size=3, padding=1)
        self.relu = nn.ReLU()
        self.pool = nn.MaxPool2d(2)
        self.adapt = nn.AdaptiveAvgPool2d((4,4))
        self.flatten = nn.Flatten()
        
    def forward(self, x):
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)
        x = self.adapt(x)
        x = self.flatten(x)
        
        return x
    
class ModelGerakan(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnn = CNNframe()
        self.gru = nn.GRU(input_size=512, hidden_size=64, batch_first=True)
        self.fc = nn.Linear(64, 4)
        
    def forward(self, x):
        selisih = x[:, 1:] - x[:, :-1]
        selisih = torch.cat((torch.zeros_like(x[:, :1]), selisih), dim=1)
        x = torch.cat((x, selisih), dim=2) 
        
        batch, jumlah_frame, kanal, tinggi, lebar = x.shape
        gambar = x.reshape(batch * jumlah_frame, kanal, tinggi, lebar)
        fitur = self.cnn(gambar)
        fitur = fitur.reshape(batch, jumlah_frame, self.gru.input_size)
        
        _, hidden = self.gru(fitur)
        return self.fc(hidden[-1])