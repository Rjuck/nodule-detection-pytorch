import torch.nn as nn
from torchvision import models

"""
Binary classification model (output: 1 logit).
"""
def build_model(model_name="resnet50", pretrained=True, dropout=0.3):
    match model_name:
        case "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None           
            model = models.resnet18(weights=weights)                                   
            in_features = model.fc.in_features                                          
            model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))

        case "resnet50":
            weights = models.ResNet50_Weights.DEFAULT if pretrained else None           # Getting weigths
            model = models.resnet50(weights=weights)                                    # inserting weights into model 
            in_features = model.fc.in_features                                          # number of input neurons for last layer
            model.fc = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))  # changing the last layes with only one output for binary classification (input:2048 -> output:1)
        
        case "densenet121":
            weights = models.DenseNet121_Weights.DEFAULT if pretrained else None          
            model = models.densenet121(weights=weights)                                    
            in_features = model.classifier.in_features                                          
            model.classifier = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))
        
        case "efficientnet_b0":
            weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None          
            model = models.efficientnet_b0(weights=weights)                                    
            in_features = model.classifier[1].in_features                                          
            model.classifier[1] = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))
        
        case "efficientnet_v2_s":   # more efficient version of efficientnet more parameter, but faster
            weights = models.EfficientNet_V2_S_Weights.DEFAULT if pretrained else None
            model = models.efficientnet_v2_s(weights=weights)
            in_features = model.classifier[1].in_features
            model.classifier[1] = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))

        case "convnext_tiny":       # standard CNN 
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            model = models.convnext_tiny(weights=weights)
            in_features = model.classifier[2].in_features
            model.classifier[2] = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))

        case "swin_t":
            weights = models.Swin_T_Weights.DEFAULT if pretrained else None
            model = models.swin_t(weights=weights)
            in_features = model.head.in_features
            model.head = nn.Sequential(nn.Dropout(p=dropout), nn.Linear(in_features, 1))
        
        case _:
            supported = ["resnet18", "resnet50", "densenet121", "efficientnet_b0", "efficientnet_V2_s", "convnext_tiny", "swin_t"]
            raise ValueError(f"Model '{model_name}' non supportato. Scegli tra: {supported}")
    
    model.name = model_name
    return model

# TODO: studiare swin_t e convnext_tiny, e rivedere un po' tutte le caratteristiche dei modelli usati