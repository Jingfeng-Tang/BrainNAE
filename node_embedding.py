import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init



class E2EBlock(torch.nn.Module):
    def __init__(self, in_planes, planes, example, bias=False):
        super(E2EBlock, self).__init__()
        self.d = example.size(3)  
        
        self.cnn1 = torch.nn.Conv2d(in_planes, planes, (1, self.d), bias=bias)
        
        self.cnn2 = torch.nn.Conv2d(in_planes, planes, (self.d, 1), bias=bias)

    def forward(self, x):
        
        a = self.cnn1(x)  # (Batch, planes, N, 1)
        b = self.cnn2(x)  # (Batch, planes, 1, N)

        
        
        
        return torch.cat([a] * self.d, 3) + torch.cat([b] * self.d, 2)


class KawaharaBNCNN_NodeEmbedding(torch.nn.Module):
    

    def __init__(self, example):
        print('\nInitializing (Kawahara et al., 2016) BrainNetCNN for node Embedding...')
        super(KawaharaBNCNN_NodeEmbedding, self).__init__()
        self.in_planes = example.size(1)  
        self.d = example.size(3)  
        self.e2e_filters_1 = 32
        self.e2e_filters_2 = 32
        self.e2n_filters_1 = 32
        self.e2n_filters_2 = 64

        
        self.node_embedding_dim = self.e2n_filters_2

        self.e2e_conv1 = E2EBlock(self.in_planes, self.e2e_filters_1, example, bias=True)
        self.e2e_conv2 = E2EBlock(self.e2e_filters_1, self.e2e_filters_2, example, bias=True)

        
        self.E2N = torch.nn.Conv2d(self.e2n_filters_1, self.e2n_filters_2, (1, self.d))
        # self.apply(self._init_conv_weights)

    # @staticmethod
    # def _init_conv_weights(m):
    #     if isinstance(m, torch.nn.Conv2d):
    #         nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='leaky_relu', a=0.33)
    #         if m.bias is not None:
    #             nn.init.constant_(m.bias, 0.0)


    def forward(self, x):
        

        
        out = F.leaky_relu(self.e2e_conv1(x), negative_slope=0.33)
        

        
        out = F.leaky_relu(self.e2e_conv2(out), negative_slope=0.33)

        
        out = F.leaky_relu(self.E2N(out), negative_slope=0.33)

        # (Batch, Node_dim, Nodes, 1)
        out = out.permute(0, 1, 2, 3)

        return out




if __name__ == '__main__':
    BATCH_SIZE = 10  
    NUM_CHANNELS = 1  
    NUM_NODES = 116  

    
    E2E_FILTERS_1 = 32
    
    NODE_EMBEDDING_DIM = 32

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    
    example_tensor = torch.randn(1, NUM_CHANNELS, NUM_NODES, NUM_NODES)

    
    model = KawaharaBNCNN_NodeEmbedding(
        example=example_tensor
    ).to(device)

    print("--- Model Architecture (for Node Embeddings) ---")
    print(model)

    
    dummy_input = torch.randn(BATCH_SIZE, NUM_CHANNELS, NUM_NODES, NUM_NODES).to(device)

    model.eval()  
    with torch.no_grad():  
        node_embeddings = model(dummy_input)

    print("\n--- Runtime Results ---")
    print(f"Input shape (Batch, Channels, Nodes, Nodes): {dummy_input.shape}")
    print(f"Output node embedding shape (Batch, Nodes, Nodes, EmbeddingDim): {node_embeddings.shape}")
