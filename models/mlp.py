import torch.nn as nn

def build_MLP(in_dim, num_classes, projection_dim=128, head_type='linear'):
    if head_type == 'linear':
        mlp = nn.Linear(in_dim, 2 * num_classes, bias=False)
    elif head_type == 'mlp2':
        mlp = nn.Sequential(nn.Linear(in_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, 2 * num_classes))
    elif head_type == 'mlp3':
        mlp = nn.Sequential(nn.Linear(in_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, 2 * num_classes))
    elif head_type == 'mlp4':
        mlp = nn.Sequential(nn.Linear(in_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, 2 * num_classes))
    elif head_type == 'mlp5':
        mlp = nn.Sequential(nn.Linear(in_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, projection_dim),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, 2 * num_classes))
    elif head_type == 'mlp2bn':
        mlp = nn.Sequential(nn.Linear(in_dim, projection_dim),
                                        nn.BatchNorm1d(projection_dim, momentum=0.001),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, 2 * num_classes))
    elif head_type == 'mlp3bn':
        mlp = nn.Sequential(nn.Linear(in_dim, projection_dim),
                                        nn.BatchNorm1d(projection_dim, momentum=0.001),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, projection_dim),
                                        nn.BatchNorm1d(projection_dim, momentum=0.001),
                                        nn.ReLU(),
                                        nn.Linear(projection_dim, 2 * num_classes))
    for m in mlp.modules():
        if isinstance(m, nn.Conv2d):
            nn.init.kaiming_normal_(m.weight,
                                    mode='fan_out',
                                    nonlinearity='leaky_relu')
        elif isinstance(m, nn.BatchNorm2d):
            nn.init.constant_(m.weight, 1.0)
            nn.init.constant_(m.bias, 0.0)
        elif isinstance(m, nn.Linear):
            nn.init.xavier_normal_(m.weight)
            if m.bias is not None:
                nn.init.constant_(m.bias, 0.0)
    
    return mlp