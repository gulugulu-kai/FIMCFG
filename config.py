data_dict = {
    0: '100Leaves',
    1: 'Scene-15',
}


def get_config(flag=0):
    """Determine the parameter information of the model"""
    data_name = data_dict[flag]
    if data_name in ['100Leaves']:
        return dict(
            dataset=data_name,
            topk=10,
            missing_rate=0.5,
            n_clustering=100,
            view_num=3,
            method='heat',
            o_dim=32,
            training=dict(
                lr=1.0e-4,
                epoch=200,
                pretrain_epoch=200,
                communication = 3,
                batch_size = 128,
                lamb_re = 1.0,
                lamb_re_f = 0.1,
                lamb_kl = 1.0,
                lamb_rbf=1.0,
                lamb_project=1.0,
                attention_heads=4,
                attention_head_dim=32,
                attention_global_bias=1.0,
                attention_alpha=0.5,
                use_attention_graph=True,
                reliability_enabled=False,
                graph_aggregation='silhouette',
                graph_consistency_temperature=0.1,
                reliability_weighted_kl=True,
                kl_weight_floor=1e-3,
                attention_topk=10,
                propagation_topk=10,
                rbf_temperature=1.0,
                data_seed=3,
            ),
            Autoencoder=dict(
                gatEncoder1=[
                    [64, 1024, 1024, 1024, 32],
                    [64, 1024, 1024, 1024, 32],
                    [64, 1024, 1024, 1024, 32],
                ],
                activations=[
                    'relu',
                    'relu',
                    'relu',
                ],
                batchnorm=True,
            )
        )
    if data_name in ['Scene-15']:
        return dict(
            dataset=data_name,
            topk=10,
            missing_rate=0.5,
            n_clustering=15,
            view_num=3,
            method='heat',
            o_dim=32,
            training=dict(
                lr=1.0e-4,
                epoch=200,
                pretrain_epoch=200,
                communication=3,
                batch_size=128,
                lamb_re=1.0,
                lamb_re_f=0.1,
                lamb_kl=1.0,
                lamb_rbf=1.0,
                lamb_project=1.0,
                attention_heads=4,
                attention_head_dim=32,
                attention_global_bias=1.0,
                attention_alpha=0.5,
                use_attention_graph=True,
                reliability_enabled=False,
                graph_aggregation='silhouette',
                graph_consistency_temperature=0.1,
                reliability_weighted_kl=True,
                kl_weight_floor=1e-3,
                attention_topk=10,
                propagation_topk=10,
                rbf_temperature=1.0,
                data_seed=3,
            ),
            Autoencoder=dict(
                gatEncoder1=[
                    [20, 1024, 1024, 1024, 32],
                    [59, 1024, 1024, 1024, 32],
                    [40, 1024, 1024, 1024, 32],
                ],
                activations=['relu', 'relu', 'relu'],
                batchnorm=True,
            )
        )
