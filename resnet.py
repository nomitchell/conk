import torch
import torch.nn as nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    """Basic residual block for ResNet-18/34"""
    expansion = 1

    def __init__(self, in_channels, out_channels, stride=1, downsample=None):
        super(BasicBlock, self).__init__()
        
        # First conv layer
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                              stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        
        # Second conv layer
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3,
                              stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        
        self.downsample = downsample
        self.stride = stride

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = F.relu(out)

        return out


class L2Quantizer(nn.Module):
    """L2-based vector quantizer using k-means cluster centers"""
    
    def __init__(self, feature_dim, num_classes=10, centers_per_class=1):
        super(L2Quantizer, self).__init__()
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.centers_per_class = centers_per_class
        
        # Centers will be initialized during fit() method
        self.register_buffer('centers', torch.zeros(num_classes * centers_per_class, feature_dim))
        self.register_buffer('fitted', torch.tensor(False))
        
    def fit(self, features, labels, max_iters=100):
        """Fit k-means centers for each class - Vectorized implementation"""
        print("Fitting quantizer centers...")
        
        # Move to appropriate device and ensure float32
        features = features.float()
        labels = labels.long()
        
        # Pre-allocate centers tensor
        centers = torch.zeros(self.num_classes * self.centers_per_class, self.feature_dim, 
                            device=features.device, dtype=features.dtype)
        
        if self.centers_per_class == 1:
            # Vectorized class mean computation
            unique_labels = torch.arange(self.num_classes, device=features.device)
            for i, class_id in enumerate(unique_labels):
                class_mask = (labels == class_id)
                if class_mask.sum() > 0:
                    centers[i] = features[class_mask].mean(dim=0)
                else:
                    # Handle empty class - use random initialization from global mean
                    centers[i] = features.mean(dim=0) + 0.01 * torch.randn(self.feature_dim, device=features.device)
        else:
            # Multiple centers per class - run vectorized k-means
            for class_id in range(self.num_classes):
                class_mask = (labels == class_id)
                class_features = features[class_mask]
                
                if len(class_features) == 0:
                    # Handle empty class
                    start_idx = class_id * self.centers_per_class
                    end_idx = start_idx + self.centers_per_class
                    centers[start_idx:end_idx] = features.mean(dim=0).unsqueeze(0).repeat(self.centers_per_class, 1)
                    continue
                
                # Run vectorized k-means for this class
                class_centers = self._vectorized_kmeans(class_features, self.centers_per_class, max_iters)
                start_idx = class_id * self.centers_per_class
                end_idx = start_idx + self.centers_per_class
                centers[start_idx:end_idx] = class_centers
        
        self.centers = centers
        self.fitted = torch.tensor(True)
        print(f"Fitted {len(self.centers)} centers")
        
    def _vectorized_kmeans(self, data, k, max_iters=100, tol=1e-6):
        """Vectorized k-means implementation for maximum speed"""
        n, d = data.shape
        device = data.device
        
        if k >= n:
            # If we need more centers than data points, pad with data
            centers = data.clone()
            if k > n:
                # Repeat some points
                extra = k - n
                repeat_indices = torch.randperm(n, device=device)[:extra]
                extra_centers = data[repeat_indices] + 0.01 * torch.randn(extra, d, device=device)
                centers = torch.cat([centers, extra_centers], dim=0)
            return centers
        
        # Initialize centers using k-means++
        centers = self._kmeans_plus_plus_init(data, k)
        
        prev_centers = centers.clone()
        
        for iteration in range(max_iters):
            # Vectorized distance computation: [n, k]
            # Using efficient squared distance: ||x-c||^2 = ||x||^2 + ||c||^2 - 2*x*c
            data_sq_norms = (data ** 2).sum(dim=1, keepdim=True)  # [n, 1]
            centers_sq_norms = (centers ** 2).sum(dim=1, keepdim=True).T  # [1, k]
            dot_product = torch.mm(data, centers.T)  # [n, k]
            
            distances_sq = data_sq_norms + centers_sq_norms - 2 * dot_product
            assignments = distances_sq.argmin(dim=1)  # [n]
            
            # Vectorized center updates using scatter operations
            new_centers = torch.zeros_like(centers)
            counts = torch.zeros(k, device=device, dtype=torch.float32)
            
            # Use scatter_add for efficient accumulation
            assignments_expanded = assignments.unsqueeze(1).expand(-1, d)
            new_centers.scatter_add_(0, assignments_expanded, data)
            counts.scatter_add_(0, assignments, torch.ones(n, device=device))
            
            # Avoid division by zero
            counts = torch.clamp(counts, min=1.0)
            new_centers = new_centers / counts.unsqueeze(1)
            
            # Check convergence using vectorized operations
            center_shift = torch.norm(new_centers - prev_centers, dim=1).max()
            if center_shift < tol:
                break
                
            prev_centers = centers.clone()
            centers = new_centers
            
        return centers
    
    def _kmeans_plus_plus_init(self, data, k):
        """K-means++ initialization for better convergence"""
        n, d = data.shape
        device = data.device
        
        centers = torch.zeros(k, d, device=device, dtype=data.dtype)
        
        # Choose first center randomly
        centers[0] = data[torch.randint(n, (1,), device=device)]
        
        for i in range(1, k):
            # Compute distances to nearest existing center for all points
            distances_to_centers = torch.cdist(data, centers[:i])  # [n, i]
            min_distances_sq = distances_to_centers.min(dim=1)[0] ** 2  # [n]
            
            # Choose next center with probability proportional to squared distance
            probabilities = min_distances_sq / min_distances_sq.sum()
            cumulative_probs = probabilities.cumsum(dim=0)
            r = torch.rand(1, device=device)
            chosen_idx = (cumulative_probs >= r).nonzero(as_tuple=True)[0][0]
            centers[i] = data[chosen_idx]
            
        return centers
    
    def forward(self, x):
        """Quantize features to nearest centers - Optimized version"""
        if not self.fitted:
            raise RuntimeError("Quantizer must be fitted before use")
        
        # Optimized distance computation using broadcasting
        # ||x - c||^2 = ||x||^2 + ||c||^2 - 2*x*c
        x_sq_norms = (x ** 2).sum(dim=1, keepdim=True)  # [batch_size, 1]
        c_sq_norms = (self.centers ** 2).sum(dim=1, keepdim=True).T  # [1, num_centers]
        dot_product = torch.mm(x, self.centers.T)  # [batch_size, num_centers]
        
        distances_sq = x_sq_norms + c_sq_norms - 2 * dot_product
        nearest_indices = distances_sq.argmin(dim=1)
        
        # Return quantized vectors using advanced indexing
        return self.centers[nearest_indices]
    
    def get_center_assignments(self, x):
        """Get the center assignments for features - Optimized version"""
        if not self.fitted:
            raise RuntimeError("Quantizer must be fitted before use")
        
        # Use same optimized distance computation
        x_sq_norms = (x ** 2).sum(dim=1, keepdim=True)
        c_sq_norms = (self.centers ** 2).sum(dim=1, keepdim=True).T
        dot_product = torch.mm(x, self.centers.T)
        
        distances_sq = x_sq_norms + c_sq_norms - 2 * dot_product
        return distances_sq.argmin(dim=1)
    
    def get_quantization_error(self, x):
        """Compute quantization error efficiently"""
        if not self.fitted:
            raise RuntimeError("Quantizer must be fitted before use")
            
        # Get quantized features and compute L2 error
        quantized = self.forward(x)
        error = torch.norm(x - quantized, p=2, dim=1)
        return error.mean().item(), error


class ResNet(nn.Module):
    """ResNet implementation for CIFAR-10 with optional quantization"""
    
    def __init__(self, block, layers, num_classes=10, use_quantizer=False, centers_per_class=1):
        super(ResNet, self).__init__()
        
        self.in_channels = 64
        self.use_quantizer = use_quantizer
        
        # Initial conv layer (modified for CIFAR-10's 32x32 images)
        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        
        # Residual layers
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        
        # Global average pooling (feature extractor output)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Feature dimension after global average pooling
        self.feature_dim = 512 * block.expansion
        
        # Optional quantizer between feature extractor and classifier
        if use_quantizer:
            self.quantizer = L2Quantizer(self.feature_dim, num_classes, centers_per_class)
        else:
            self.quantizer = None
            
        # Classifier
        self.fc = nn.Linear(self.feature_dim, num_classes)
        
        # Initialize weights
        self._initialize_weights()
    
    def get_features(self, x):
        """Extract features (g_phi) - everything before quantizer/classifier"""
        x = self.conv1(x)
        x = self.bn1(x)
        x = F.relu(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return x
    
    def classify(self, features):
        """Classify features (g_theta) - just the final classifier"""
        return self.fc(features)

    def _make_layer(self, block, out_channels, blocks, stride=1):
        downsample = None
        
        # Check if we need to downsample
        if stride != 1 or self.in_channels != out_channels * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.in_channels, out_channels * block.expansion,
                         kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * block.expansion),
            )

        layers = []
        layers.append(block(self.in_channels, out_channels, stride, downsample))
        self.in_channels = out_channels * block.expansion
        
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels))

        return nn.Sequential(*layers)

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        # Extract features
        features = self.get_features(x)
        
        # Apply quantization if enabled
        if self.use_quantizer and self.quantizer is not None:
            features = self.quantizer(features)
        
        # Classify
        output = self.classify(features)
        return output


def resnet18(num_classes=10, use_quantizer=False, centers_per_class=1):
    """Constructs a ResNet-18 model for CIFAR-10"""
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes, 
                  use_quantizer=use_quantizer, centers_per_class=centers_per_class)


if __name__ == "__main__":
    # Test the model
    model = resnet18()
    x = torch.randn(1, 3, 32, 32)  # CIFAR-10 input size
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
