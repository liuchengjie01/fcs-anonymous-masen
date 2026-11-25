import torch
import torch.nn as nn
import torch.nn.functional as F

from dataloader import AgentNegativeSampler

SEQ_LEN = 30



class GRU_VAE(nn.Module):
    def __init__(self, input_dim, hidden_dim, latent_dim):
        super(GRU_VAE, self).__init__()

        self.encoder_gru = nn.GRU(input_dim, hidden_dim, batch_first=True)
        self.fc_mu = nn.Linear(hidden_dim, latent_dim)
        self.fc_logvar = nn.Linear(hidden_dim, latent_dim)

        self.decoder_fc = nn.Linear(latent_dim, hidden_dim)
        self.decoder_gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.output_layer = nn.Linear(hidden_dim, input_dim)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std

    def forward(self, x):
        # x shape: (batch, seq_len, input_dim)
        _, h = self.encoder_gru(x)  
        h = h.squeeze(0)

        mu = self.fc_mu(h)
        logvar = self.fc_logvar(h)
        z = self.reparameterize(mu, logvar)

        z_projected = self.decoder_fc(z).unsqueeze(1)  # (batch, 1, hidden_dim)

        z_repeated = z_projected.repeat(1, SEQ_LEN, 1)

        out, _ = self.decoder_gru(z_repeated)
        recon_x = self.output_layer(out)

        return recon_x, mu, logvar


from abc import abstractmethod, ABC

from torch.distributions import Normal, kl_divergence
from torch.nn.functional import softplus
import pytorch_lightning as pl


class VAEAnomalyDetection(pl.LightningModule, ABC):
    """
    Variational Autoencoder (VAE) for anomaly detection. The model learns a low-dimensional representation of the input
    data using an encoder-decoder architecture, and uses the learned representation to detect anomalies.

    The model is trained to minimize the Kullback-Leibler (KL) divergence between the learned distribution of the latent
    variables and the prior distribution (a standard normal distribution). It is also trained to maximize the likelihood
    of the input data under the learned distribution.

    This implementation uses PyTorch Lightning to simplify training and improve reproducibility.
    """

    def __init__(self, latent_size: int, L: int = 10, lr: float = 1e-3, log_steps: int = 1_000, neg_sampler: AgentNegativeSampler = None, original_vae: bool = False):
        """
        Initializes the VAEAnomalyDetection model.

        Args:
            input_size (int): Number of input features.
            latent_size (int): Size of the latent space.
            L (int, optional): Number of samples in the latent space to detect the anomaly. Defaults to 10.
            lr (float, optional): Learning rate. Defaults to 1e-3.
            log_steps (int, optional): Number of steps between each logging. Defaults to 1_000.
        """
        super().__init__()
        self.L = L
        self.lr = lr
        self.latent_size = latent_size
        self.prior = Normal(0, 1)
        self.log_steps = log_steps
        self.original_vae = original_vae
        self.neg_sampler = neg_sampler if neg_sampler is not None else AgentNegativeSampler(max_neg_weight=1.0)

    @abstractmethod
    def make_encoder(self, input_size: int, latent_size: int) -> nn.Module:
        """
        Abstract method to create the encoder network.

        Args:
            input_size (int): Number of input features.
            latent_size (int): Size of the latent space.

        Returns:
            nn.Module: Encoder network.
        """
        pass

    @abstractmethod
    def make_decoder(self, latent_size: int, output_size: int) -> nn.Module:
        """
        Abstract method to create the decoder network.

        Args:
            latent_size (int): Size of the latent space.
            output_size (int): Number of output features.

        Returns:
            nn.Module: Decoder network.
        """
        pass

    @abstractmethod
    def get_encoder(self) -> nn.Module:
        """
        Abstract method to get the encoder network.

        Returns:
            nn.Module: Encoder network.
        """
        pass

    def forward(self, x: torch.Tensor, g: torch.Tensor, lengths: torch.Tensor, device, beta=1.0, intent_weight=6.0, task_ids=None, app_names=None, hard_ratio=0.0, neg_weight=0.0) -> dict:
        """
        Computes the forward pass of the model and returns the loss and other relevant information.

        Args:
            x (torch.Tensor): Input data. Shape [batch_size, seq_len, num_features].
            lengths: [batch_size] the valid length of each trajectory in the batch.

        Returns:
            Dictionary containing:
            - loss: Total loss.
            - kl: KL-divergence loss.
            - recon_loss: Reconstruction loss.
            - recon_mu: Mean of the reconstructed input.
            - recon_sigma: Standard deviation of the reconstructed input.
            - latent_dist: Distribution of the latent space.
            - latent_mu: Mean of the latent space.
            - latent_sigma: Standard deviation of the latent space.
            - z: Sampled latent space.
            :param g:
            :param x:
            :param lengths:

        """
        # 1. prediction
        pred_result = self.predict(x, g, lengths)

        # 15, 384, 384, 19
        a, o, f, p_id = x[:, :, :15], x[:, :, 15:399], x[:, :, 399:783], x[:, :, 783:]

        # 2. create mask [batch_size, seq_len]
        mask = torch.arange(x.size(1)).expand(len(lengths), x.size(1)).to(x.device) < lengths.unsqueeze(1).to(x.device)

        # 2.5 construct weight feature
        feature_weights = torch.ones(x.size(-1) - 1, device=device)
        feature_weights_a = 1.0    # Action
        feature_weights_o = 1.0  # Object
        feature_weights_f = 1.0 # Focused text
        feature_weights_p = 1.0 
        # 3. compute log like
        x_unsqueezed = torch.cat([a,o,f], dim=-1).unsqueeze(0)  # unsqueeze to broadcast input across sample dimension (L)
        log_p_raw = Normal(pred_result['recon_mu'], pred_result['recon_sigma'] + 1e-6).log_prob(
            x_unsqueezed)  # average over sample dimension
        log_p_raw_a = log_p_raw[:, :, :, :15].mean(dim=-1)  
        log_p_raw_o = log_p_raw[:, :, :, 15:399].mean(dim=-1)  
        log_p_raw_f = log_p_raw[:, :, :, 399:783].mean(dim=-1)          
        

        p_target = p_id.argmax(dim=-1).long()  
        p_target_expanded = p_target.unsqueeze(0).expand(self.L, -1, -1)  
        p_logits = pred_result['logits_p'].view(self.L, x.size(0), x.size(1), -1)  
        p_target_flat = p_target_expanded.reshape(-1)  
        p_logits_flat = p_logits.reshape(-1, p_logits.size(-1))  
        ce_loss = F.cross_entropy(p_logits_flat, p_target_flat, reduction='none')
        log_p_pkg = -ce_loss.view(self.L, x.size(0), x.size(1)) 
        
        
        log_p_steps = log_p_raw_a * feature_weights_a + log_p_raw_o * feature_weights_o + log_p_raw_f * feature_weights_f + log_p_pkg * feature_weights_p  
        log_p_masked = (log_p_steps / 4) * mask.unsqueeze(0) 
        log_lik = (log_p_masked.mean(dim=0).sum(dim=-1) / (lengths.float() + 1e-8)).mean()
        
        predicted_g = pred_result['predicted_goal_emb'] 
        g_target = g.unsqueeze(0).expand(self.L, -1, -1) 
        sim_val = F.cosine_similarity(predicted_g, g_target, dim=-1)  
        intent_loss = 1 - sim_val.mean()  
        # ============================ negative loss start ============================
        neg_loss = torch.tensor(0.0, device=device)
        # neg_weight = 0.0
        if neg_weight > 0.0:
            neg_g, is_hard_mask, is_valid_mask = self.neg_sampler.sample_neg_goals(g, task_ids, app_names, hard_ratio)

            pred_result_neg = self.predict(x, neg_g, lengths)
            p_logits_neg = pred_result_neg['logits_p'].view(self.L, x.size(0), x.size(1), -1)
            ce_loss_neg = F.cross_entropy(p_logits_neg.reshape(-1, p_logits_neg.size(-1)), p_target_flat, reduction='none')
            log_p_pkg_neg = -ce_loss_neg.view(self.L, x.size(0), x.size(1))
            log_p_raw_neg = Normal(pred_result_neg['recon_mu'], 
                               pred_result_neg['recon_sigma'] + 1e-6).log_prob(x_unsqueezed)
            log_p_raw_neg_a = log_p_raw_neg[:, :, :, :15].mean(dim=-1)
            log_p_raw_neg_o = log_p_raw_neg[:, :, :, 15:399].mean(dim=-1)
            log_p_raw_neg_f = log_p_raw_neg[:, :, :, 399:783].mean(dim=-1)
            log_p_steps_neg = ((log_p_raw_neg_a * feature_weights_a 
                                + log_p_raw_neg_o * feature_weights_o 
                                + log_p_raw_neg_f * feature_weights_f
                                + log_p_pkg_neg * feature_weights_p) / 4) * mask.unsqueeze(0)
            float_lengths = lengths.float() + 1e-8
            log_lik_neg_per_sample = log_p_steps_neg.mean(dim=0).sum(dim=-1) / float_lengths
            log_lik_pos_per_sample = log_p_masked.mean(dim=0).sum(dim=-1) / float_lengths 
            per_sample_hinge_loss = torch.clamp(log_lik_neg_per_sample - log_lik_pos_per_sample + 2.0, min=0.0)
            weights = torch.where(is_hard_mask == 1.0, 0.2, 0.8) * is_valid_mask
            neg_loss = (per_sample_hinge_loss * weights).sum() / (is_valid_mask.sum() + 1e-8)
            
        # ============================ negative loss end ============================
        target_free_bits = 2.0 
        kl_per_sample = kl_divergence(pred_result['latent_dist'], self.prior)
        kl = kl_per_sample.mean(0).sum()
        kl_loss = torch.clamp(kl - target_free_bits, min=0.0)   
        loss = beta * kl_loss - log_lik + intent_weight * intent_loss + neg_weight * neg_loss

        log_p_p = (log_p_pkg * mask.unsqueeze(0)).sum() / (lengths.sum() * self.L)
        log_p_x = (log_p_masked).sum() / (lengths.sum() * self.L)
        return dict(
            loss=loss, 
            kl=kl,
            kl_loss=kl_loss, 
            recon_loss=log_lik,
            neg_loss=neg_loss,
            intent_loss=intent_loss,
            log_p_x=log_p_x, 
            log_p_pkg=log_p_p,
            log_p_steps=log_p_masked.mean(dim=0),
            **pred_result
            )

    def predict(self, x, g, lengths) -> dict:
        """
        Compute the output of the VAE. Does not compute the loss compared to the forward method.

        Args:
            x: Input tensor of shape [batch_size, input_size].

        Returns:
            Dictionary containing:
            - latent_dist: Distribution of the latent space.
            - latent_mu: Mean of the latent space.
            - latent_sigma: Standard deviation of the latent space.
            - recon_mu: Mean of the reconstructed input.
            - recon_sigma: Standard deviation of the reconstructed input.
            - z: Sampled latent space.

        """
        batch_size, seq_len, last_dim = x.shape

        # 1. get the space parameter in latent space
        g_expand = g.unsqueeze(1).expand(-1, seq_len, -1)
        if self.original_vae:
            g_expand = torch.zeros_like(g_expand)
        x_conditioned = torch.cat([x, g_expand], dim=-1)
        encode_data = self.encoder(x_conditioned, lengths)
        latent_mu, latent_sigma = encode_data.chunk(2, dim=1)  
        latent_sigma = softplus(latent_sigma)
        dist = Normal(latent_mu, latent_sigma)

        # 2. sampling in distribution L times
        z = dist.rsample([self.L])  # shape: [L, batch_size, latent_size]
        g_expand_dec = g.unsqueeze(0).expand(self.L, -1, -1)
        if self.original_vae:
            g_expand_dec = torch.zeros_like(g_expand_dec)
        z_conditioned = torch.cat([z, g_expand_dec], dim=-1)
        _, goal_size = g.shape
        z = z_conditioned.view(self.L * batch_size, self.latent_size + goal_size)

        # 3. decode to MAX LEN step
        # print(f'decode data shape: {decode_data.shape}')
        recon_mu, recon_sigma, logits_p = self.decoder(z)

        # predicted_goal_emb shape: [L*batch, goal_dim]
        predicted_goal_emb = self.intent_regressor(recon_mu)
        predicted_goal_emb = predicted_goal_emb.view(self.L, batch_size, -1)

        recon_mu = recon_mu.view(self.L, batch_size, seq_len, last_dim - 19)
        recon_sigma = recon_sigma.view(self.L, batch_size, seq_len, last_dim - 19)
        return dict(latent_dist=dist, latent_mu=latent_mu,
                    latent_sigma=latent_sigma, recon_mu=recon_mu,
                    recon_sigma=recon_sigma, z=z, logits_p=logits_p, predicted_goal_emb=predicted_goal_emb)

    def is_anomaly(self, x: torch.Tensor, step_lengths, alpha: float = 0.05, beta: float = 1e-2):
        """
        Determines if input samples are anomalous based on a given threshold.

        Args:
            x: Input tensor of shape (batch_size, num_features).
            alpha: Anomaly threshold. Values with probability lower than alpha are considered anomalous.

        Returns:
            A binary tensor of shape (batch_size,) where `True` represents an anomalous sample and `False` represents a
            normal sample.
            :param beta:
            :param alpha:
            :param x:
            :param step_lengths:
        """
        step_p, p = self.reconstructed_probability(x)
        for i in range(x.shape[0]):
            if p[i] < alpha:
                print(f'Anomaly: {p[i]} < {alpha}')
                actual_length = step_lengths[i]
                for s in range(actual_length):
                    if step_p[i, s] < beta:
                        print(f'Anomaly [{i}] step [{s}]: {step_p[i, s]} < {beta}')
            else:
                print(f'Tra[{i}] NORMAL.')

    def reconstructed_probability(self, x: torch.Tensor) -> tuple:
        """
        Computes the probability density of the input samples under the learned
        distribution of reconstructed data.

        Args:
            x: Input data tensor of shape (batch_size, num_features).

        Returns:
            A tensor of shape (batch_size,) containing the probability densities of
            the input samples under the learned distribution of reconstructed data.
        """
        with torch.no_grad():
            pred = self.predict(x)
        recon_dist = Normal(pred['recon_mu'], pred['recon_sigma'])
        x = x.unsqueeze(0)

        # 2. compute log_prob in each step
        log_p_raw = recon_dist.log_prob(x)

        # 3. compute average
        step_log_p = log_p_raw.sum(dim=-1)
        step_probs = step_log_p.exp().mean(dim=0)

        traj_log_p = step_log_p.sum(dim=-1)
        traj_probs = traj_log_p.exp().mean(dim=0)

        return step_probs, traj_probs

    def generate(self, batch_size: int = 1) -> torch.Tensor:
        """
        Generates a batch of samples from the learned prior distribution.

        Args:
            batch_size: Number of samples to generate.

        Returns:
            A tensor of shape (batch_size, num_features) containing the generated
            samples.
        """
        z = self.prior.sample((batch_size, self.latent_size))
        recon_mu, recon_sigma = self.decoder(z).chunk(2, dim=1)
        recon_sigma = softplus(recon_sigma)
        return recon_mu + recon_sigma * torch.rand_like(recon_sigma)

    def training_step(self, batch, batch_idx):
        x = batch
        loss = self.forward(x)
        if self.global_step % self.log_steps == 0:
            self.log('train/loss', loss['loss'])
            self.log('train/loss_kl', loss['kl'], prog_bar=False)
            self.log('train/loss_recon', loss['recon_loss'], prog_bar=False)
            self._log_norm()

        return loss

    def validation_step(self, batch, batch_idx):
        x = batch
        loss = self.forward(x)
        self.log('val/loss_epoch', loss['loss'], on_epoch=True)
        self.log('val_kl', loss['kl'], self.global_step)
        self.log('val_recon_loss', loss['recon_loss'], self.global_step)

        return loss

    def configure_optimizers(self):
        return torch.optim.Adam(self.parameters(), lr=self.lr)

    def _log_norm(self):
        norm1 = sum(p.norm(1) for p in self.parameters())
        norm1_grad = sum(p.grad.norm(1) for p in self.parameters() if p.grad is not None)
        self.log('norm1_params', norm1)
        self.log('norm1_grad', norm1_grad)


class VAEAnomalyTabular(VAEAnomalyDetection):
    def __init__(self, latent_size, max_tra_len, action_dim, obj_dim, package_dim, focused_dim, neg_sampler=None, custom_hidden_size=128, training=False):
        self.max_tra_len = max_tra_len
        self.custom_hidden_size = custom_hidden_size
        self.action_dim = action_dim
        self.obj_dim = obj_dim
        self.package_dim = package_dim
        self.focused_dim = focused_dim
        super().__init__(latent_size, neg_sampler=neg_sampler)
        self.encoder = self.make_encoder()
        self.decoder = self.make_decoder()
        self.training = training

    def make_encoder(self, input_size, latent_size):
        """
        Simple encoder for tabular data.
        If you want to feed image to a VAE make another encoder function with Conv2d instead of Linear layers.
        :param input_size: number of input variables
        :param latent_size: number of output variables i.e. the size of the latent space since it's the encoder of a VAE
        :return: The untrained encoder model
        """
        return nn.Sequential(
            nn.Linear(input_size, 500),
            nn.ReLU(),
            nn.Linear(500, 200),
            nn.ReLU(),
            nn.Linear(200, latent_size * 2)
        )

    def make_decoder(self, latent_size, output_size):
        """
        Simple decoder for tabular data.
        :param latent_size: size of input latent space
        :param output_size: number of output parameters. Must have the same value of input_size
        :return: the untrained decoder
        """
        return nn.Sequential(
            nn.Linear(latent_size, 200),
            nn.ReLU(),
            nn.Linear(200, 500),
            nn.ReLU(),
            nn.Linear(500, output_size * 2)
        )

class FeatureFusionModule(nn.Module):
    def __init__(self, goal_dim=384, action_dim=16, obj_dim=384, hidden_dim=128, package_dim=50, focused_dim=384, feature_fusion=True):
        super().__init__()
        self.fusion = feature_fusion
        self.input_dim = goal_dim + action_dim + obj_dim + focused_dim + package_dim
        if self.fusion:
            # 1. simple linear layer to fuse the features
            self.goal_enc = nn.Sequential(
                nn.Linear(goal_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )

            self.action_enc = nn.Sequential(
                nn.Linear(action_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim)
            )

            self.obj_enc = nn.Sequential(
                nn.Linear(obj_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
                nn.LayerNorm(hidden_dim)
            )

            self.package_enc = nn.Linear(package_dim, hidden_dim)  
            self.focused_enc = nn.Linear(focused_dim, hidden_dim)  
            
            
            
            self.gate = nn.Sequential(
                nn.Linear(hidden_dim * 2, hidden_dim),
                nn.Sigmoid()
            )

            self.output_layer = nn.Sequential(
                nn.Linear(hidden_dim * 5, hidden_dim * 2),
                nn.ReLU(),
                nn.Linear(hidden_dim * 2, hidden_dim * 2),
                nn.LayerNorm(hidden_dim * 2)
            )
        else:
            self.no_fusion_layer = nn.Linear(self.input_dim, hidden_dim * 2)
        

    def forward(self, x):
        if self.fusion:
            a, o, f, p, g = x[:, :, :15], x[:, :, 15:399], x[:, :, 399:783], x[:, :, 783:802], x[:, :, 802:]

            a_emb = self.action_enc(a)
            o_emb = self.obj_enc(o)
            g_emb = self.goal_enc(g)
            f_emb = self.focused_enc(f)
            p_emb = self.package_enc(p)

            cxt_for_gate = torch.cat([a_emb, g_emb], dim=-1)
            o_mask = self.gate(cxt_for_gate)
            o_emb_masked = o_emb * o_mask

            combined = torch.cat([a_emb, o_emb_masked, g_emb, f_emb, p_emb], dim=-1)
            return self.output_layer(combined)
        else:
            return self.no_fusion_layer(x)

class CrossAttentionAlignment(nn.Module):
    def __init__(self, query_dim, key_dim, embed_dim):
        super().__init__()
        self.query_proj = nn.Linear(query_dim, embed_dim)
        self.key_proj = nn.Linear(key_dim, embed_dim)
        self.value_proj = nn.Linear(key_dim, embed_dim)
        self.scale = embed_dim ** 0.5

    def forward(self, x, g):
        g_unsqueezed = g.unsqueeze(1)
        
        query = self.query_proj(x)         
        key = self.key_proj(g_unsqueezed)  
        value = self.value_proj(g_unsqueezed)

        attn_scores = torch.matmul(query, key.transpose(-2, -1)) / self.scale
        attn_weights = F.softmax(attn_scores, dim=-1) 
        
        context = torch.matmul(attn_weights, value) 
        return context

class IntentRegressor(nn.Module):
    def __init__(self, trajectory_dim, goal_dim, hidden_dim=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(trajectory_dim*2, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, goal_dim)
        )

    def forward(self, recon_x):
        
        feat_max = torch.max(recon_x, dim=1)[0]  
        feat_last = recon_x[:, -1, :]  
        combined = torch.cat([feat_max, feat_last], dim=-1)  
        output = self.net(combined) 
        return F.normalize(output, p=2, dim=-1)  
    
class VAEAnomalySequence(VAEAnomalyDetection):
    def __init__(self, latent_size, max_tra_len, goal_dim, action_dim, obj_dim, package_dim, focused_dim, neg_sampler=None, custom_hidden_size=128, training=False, is_film=True, feature_fusion=True, original_vae=False):
        self.max_tra_len = max_tra_len
        self.custom_hidden_size = custom_hidden_size
        self.goal_dim = goal_dim
        self.action_dim = action_dim
        self.obj_dim = obj_dim
        self.package_dim = package_dim
        self.focused_dim = focused_dim
        self.is_film = is_film
        self.feature_fusion = feature_fusion
        super().__init__(latent_size, neg_sampler=neg_sampler, original_vae=original_vae)
        self.intent_regressor = IntentRegressor(
            trajectory_dim=action_dim + obj_dim + focused_dim, 
            goal_dim=goal_dim
        )
        self.encoder = self.make_encoder()
        self.decoder = self.make_decoder()
        self.training = training
        
        

    def make_encoder(self):
        class SequentialEncoder(nn.Module):
            def __init__(self, custom_hidden_size, latent_size, goal_dim, action_dim, obj_dim, package_dim, focused_dim, feature_fusion):
                super().__init__()
                self.fusion = FeatureFusionModule(
                    goal_dim=goal_dim, 
                    action_dim=action_dim, 
                    obj_dim=obj_dim, 
                    hidden_dim=custom_hidden_size,
                    package_dim=package_dim,
                    focused_dim=focused_dim,
                    feature_fusion=feature_fusion
                )
                self.gru = nn.GRU(
                    input_size=custom_hidden_size * 2,
                    hidden_size=custom_hidden_size,
                    num_layers=2,
                    batch_first=True,
                    dropout=0.1
                )
                self.fc = nn.Linear(custom_hidden_size, latent_size * 2)


            def forward(self, x, lengths):
                xx = self.fusion(x)
                # Skip padded time steps so the final hidden state corresponds
                # to each trajectory's last real step rather than SEQ_LEN.
                packed_x = nn.utils.rnn.pack_padded_sequence(
                    xx,
                    lengths.detach().to(device='cpu', dtype=torch.long),
                    batch_first=True,
                    enforce_sorted=False
                )
                _, h = self.gru(packed_x)
                return self.fc(h[-1])   

        return SequentialEncoder(
            custom_hidden_size=self.custom_hidden_size, 
            latent_size=self.latent_size, 
            goal_dim=self.goal_dim, 
            action_dim=self.action_dim, 
            obj_dim=self.obj_dim,
            package_dim=self.package_dim,
            focused_dim=self.focused_dim,
            feature_fusion=self.feature_fusion
        )

    def make_decoder(self):
        class SequentialDecoder(nn.Module):
            def __init__(self, latent_size, goal_dim, max_tra_len, custom_hidden_size, action_dim, obj_dim, package_dim, focused_dim, is_film):
                super().__init__()
                self.max_tra_len = max_tra_len
                self.latent_size = latent_size
                self.is_film = is_film
                if is_film:
                    self.film_gen = nn.Sequential(
                        nn.Linear(goal_dim, custom_hidden_size * 2),
                        nn.ReLU(),
                        nn.Dropout(0.3),
                        nn.Linear(custom_hidden_size * 2, custom_hidden_size * 2)
                    )
                self.fc = nn.Sequential(
                    nn.Linear(latent_size, custom_hidden_size * 2),
                    nn.ReLU(),
                    nn.Linear(custom_hidden_size * 2, custom_hidden_size * 2)
                )
                self.gru = nn.GRU(
                    input_size=custom_hidden_size * 2,
                    hidden_size=custom_hidden_size,
                    num_layers=2,
                    batch_first=True,
                    dropout=0.1
                )
                self.action_head = nn.Sequential(
                    nn.Linear(custom_hidden_size, 64),
                    nn.ReLU(),
                    nn.Linear(64, action_dim)
                )

                self.obj_head = nn.Sequential(
                    nn.Linear(custom_hidden_size, 256),
                    nn.ReLU(),
                    nn.Linear(256, obj_dim)
                )

                self.focused_head = nn.Sequential(
                    nn.Linear(custom_hidden_size, 256),
                    nn.ReLU(),
                    nn.Linear(256, focused_dim)
                )

                self.package_head = nn.Sequential(
                    nn.Linear(custom_hidden_size, 64),
                    nn.ReLU(),
                    nn.Linear(64, package_dim)
                )

                self.action_sigma_head = nn.Sequential(nn.Linear(custom_hidden_size, action_dim), nn.Softplus())
                self.obj_sigma_head = nn.Sequential(nn.Linear(custom_hidden_size, obj_dim), nn.Softplus())
                self.focused_sigma_head = nn.Sequential(nn.Linear(custom_hidden_size, focused_dim), nn.Softplus())

            def forward(self, z):
                # 0. FiLM
                if self.is_film:
                    z_pure, goal_emb = z[:, :self.latent_size], z[:, self.latent_size:]
                    film_params = self.film_gen(goal_emb)
                    gamma, beta = torch.chunk(film_params, 2, dim=-1)  
                    x = self.fc(z_pure).unsqueeze(1).repeat(1, self.max_tra_len, 1)
                    out, _ = self.gru(x)
                    
                    gamma = gamma.unsqueeze(1)  
                    beta = beta.unsqueeze(1)    
                    out = out * gamma + beta  
                else:
                    #  latent ， goal_emb
                    z_pure = z[:, :self.latent_size]

                    x = self.fc(z_pure).unsqueeze(1).repeat(1, self.max_tra_len, 1)
                    out, _ = self.gru(x)

                if self.training:
                    out = F.dropout(out, p=0.2, training=True)  
                mu_action = self.action_head(out)
                sigma_action = self.action_sigma_head(out) + 1e-6

                mu_object = self.obj_head(out)
                sigma_object = self.obj_sigma_head(out) + 1e-6

                mu_focused = self.focused_head(out)
                sigma_focused = self.focused_sigma_head(out) + 1e-6

                mu_package = self.package_head(out)

                recon_mu = torch.cat([mu_action, mu_object, mu_focused], dim=-1)
                recon_sigma = torch.cat([sigma_action, sigma_object, sigma_focused], dim=-1)
                return recon_mu, recon_sigma, mu_package

        return SequentialDecoder(self.latent_size, self.goal_dim, self.max_tra_len, self.custom_hidden_size, self.action_dim, self.obj_dim, self.package_dim, self.focused_dim, self.is_film)

    def get_encoder(self):
        return self.encoder