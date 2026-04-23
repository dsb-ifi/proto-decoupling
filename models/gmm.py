from sympy import comp
import torch 
import torch.nn as nn
from torch.nn import functional as F
import torch.distributions.multivariate_normal as mvn
import torch.distributed as dist
import torch.nn.init as init
import math

def no_autocast(func):
    def wrapper(*args, **kwargs):
        with torch.cuda.amp.autocast(enabled=False):
            return func(*args, **kwargs)
    return wrapper


class OnlineGaussianMixtureModel(nn.Module):
    def __init__(self,
    n_components=65536,
    embed_dim=256,
    eps=1e-9,
    batch_size: int = 1,
    step_size: float = 0.99,
    backprop: bool = False,
    n_partitions : int = 8,
    weight_normalization : bool = True,
    use_partitioning: bool = True,
    use_annealing: bool = True,
    rescale_means: bool = True,
    smoothing_factor_begin: float = 0.1,
    forgetting_factor_intercept: float = 0.89,
    forgetting_factor_increment: float = 0.001,

    ):
        super(OnlineGaussianMixtureModel, self).__init__()
        self.n_components = n_components
        self.embed_dim = embed_dim
        self.eps = eps
        self.world_size = dist.get_world_size()
        self.step_size = step_size
        self.n_partitions = n_partitions 
        self.use_partitioning = use_partitioning
        self.use_annealing = use_annealing
        self.rescale_means = rescale_means
        self.smoothing_factor = smoothing_factor_begin
        self.forgetting_factor_intercept = 1/(0.99-forgetting_factor_intercept)
        self.forgetting_factor_increment = forgetting_factor_increment
        # Register sufficient statistics as buffers
        self.register_buffer("suff_weight", (torch.ones(n_components) / n_components))
        self.register_buffer("suff_mean", torch.randn(n_components, embed_dim))
        self.register_buffer("suff_var", torch.rand(n_components, embed_dim) + self.eps)
        
        # Register means, variances, and weights as buffers
        self.register_buffer("weights", torch.ones(n_components) / n_components)

        self.register_buffer("means", torch.empty(n_components, embed_dim))
        init.kaiming_uniform_(self.means, a=math.sqrt(5))
        self.register_buffer("variances", torch.ones((n_components, embed_dim)))
        # Initialize sufficient statistics
        self.initialize_suff_stats(batch_size)
        
        if self.use_partitioning:
            self.register_buffer('partition_indices', torch.ones((self.n_partitions, self.n_components // self.n_partitions)))
    
    def create_partitions(self, device):
        self.partition_indices = torch.randperm(self.n_components, device=device).view(self.n_partitions, -1)
    
    def update_annealing(self, smoothing_factor):
        self.smoothing_factor = smoothing_factor
    
    @torch.no_grad()
    @no_autocast
    def compute_partitioned_responsibilities(self, Z):
        # Partition the GMM parameters into P partitions
        partitioned_weights = self.weights[self.partition_indices] # shape (p, k//p)
        partitioned_means = self.means[self.partition_indices] # shape (p, k//p, d)
        partitioned_variances = torch.clamp(self.variances[self.partition_indices], min=self.eps) # shape (p, k//p, d)

        # Compute log determinant of the covariance matrix
        log_det_cov = torch.sum(torch.log(partitioned_variances), dim=2)  # Shape (p, k//p)

        # Compute the quadratic term: (Z - μ)^T Σ^{-1} (Z - μ)
        inv_variances = 1 / partitioned_variances  # Shape (p, k//p, d)
        term1 = torch.einsum('nd,pkd->pnk', Z**2, inv_variances)   # Shape (p, n, k//p)           
        term2 = torch.einsum('nd,pkd->pnk', Z, partitioned_means * inv_variances)           # Shape (p, n, k//p)
        term3 = torch.einsum('pkd,pkd->pk', partitioned_means, partitioned_means * inv_variances)         # Shape (p, k//p)
        quadratic_term = term1 - 2 * term2 + term3[:, None, :]

        d = Z.shape[1]
        constant_term = d * torch.log(torch.tensor(2 * torch.pi))

        # Compute responsibilities
        log_likelihoods = -0.5 * (constant_term + log_det_cov[:, None, :] + quadratic_term)   # Shape (p, n, k//p)
        weighted_log_likelihoods = torch.log(partitioned_weights[:, None, :]) + log_likelihoods
        weighted_log_likelihoods = weighted_log_likelihoods * self.smoothing_factor
        partitioned_responsibilities = torch.exp(weighted_log_likelihoods - torch.logsumexp(weighted_log_likelihoods, dim=2, keepdim=True)) # Shape (p, n, k//p)


        # We scatter the partitions back to original shape of (n, k) for EM-steps
        n = Z.shape[0]
        # Initialize placeholder for responsibilities
        responsibilities = torch.zeros(n, self.n_components, device=Z.device, dtype=partitioned_responsibilities.dtype)
        # (p, n, k//p) -> (n, k)
        partitioned_responsibilities = partitioned_responsibilities.transpose(0, 1).contiguous().view(n, -1)

        # Flatten partition indices
        indices = self.partition_indices.view(-1).expand(n, -1)

        # Scatter the partitioned responsibilities into the correct K element according to the permuted indices
        responsibilities.scatter_(1, indices, partitioned_responsibilities)

        return responsibilities

    @torch.no_grad()
    @no_autocast
    def compute_responsibilities(self, Z):
        """
        Arguments:
        Z: (n, d) torch tensor
        """
        # Compute log determinant of the covariance matrix
        variances = torch.clamp(self.variances, min=self.eps)
        log_det_cov = torch.sum(torch.log(variances), dim=1)  # Shape (k,)
        

        # NOTE: This implementation does exactly the same as the above but only allocates (n,k,3) instead of (n,k,d) memory
        inv_variances = 1 / variances  # Shape (k, d)
        term1 = torch.einsum('nd,kd->nk', Z**2, inv_variances)                 # Shape (n, k)
        term2 = torch.einsum('nd,kd->nk', Z, self.means * inv_variances)           # Shape (n, k)
        term3 = torch.einsum('kd,kd->k', self.means, self.means * inv_variances)         # Shape (k)
        quadratic_term = term1 - 2 * term2 + term3[None, :]

        # Compute the constant term d * log(2π)
        d = Z.shape[1]
        constant_term = d * torch.log(torch.tensor(2 * torch.pi)) 

        # Compute log likelihoods
        log_likelihoods = -0.5 * (constant_term + log_det_cov + quadratic_term)  # Shape (n, k)

        # Do the multiplication of the weightsi in log space
        weighted_log_likelihoods = torch.log(self.weights[None, :]) + log_likelihoods

        if self.use_annealing:
            weighted_log_likelihoods = weighted_log_likelihoods * self.smoothing_factor

        # Return the normalized responsibilities
        return torch.exp(weighted_log_likelihoods - torch.logsumexp(weighted_log_likelihoods, dim=1, keepdim=True))
    
            
    @staticmethod
    @torch.no_grad()
    def concat_all_gather(tensor):
        """
        Performs all_gather operation on the provided tensors.
        *** Warning ***: torch.distributed.all_gather has no gradient.
        """
        tensors_gather = [
            torch.ones_like(tensor) for _ in range(torch.distributed.get_world_size())
        ]
        torch.distributed.all_gather(tensors_gather, tensor, async_op=False)

        output = torch.cat(tensors_gather, dim=0)
        return output
    
    @torch.no_grad()
    @no_autocast
    def initialize_suff_stats(self, batch_size):
        # Suff weights are initially initialized with 1/K, but we need to account for the batch size.
        self.suff_weight.mul_(batch_size)
        self.suff_mean = self.means * self.suff_weight[:, None]
        self.suff_var = (self.variances * self.suff_weight[:, None] 
                         + self.suff_mean.pow(2) / self.suff_weight[:, None])

    
    @torch.no_grad()
    @no_autocast
    def expectation_step(self, Z):
        if self.use_partitioning:
            responsibilities = self.compute_partitioned_responsibilities(Z)
        else:
            responsibilities = self.compute_responsibilities(Z)

        #Celaya, E. and Agostini, A., 2015. Online EM with weight-based forgetting. Neural computation, 27(5), pp.1142-1157.
        component_activity = responsibilities.mean(dim=0)
        weighted_step_size = (self.step_size**component_activity)

        self.suff_weight = (weighted_step_size * self.suff_weight 
                + ((1-weighted_step_size)/(1-self.step_size)) 
                * (torch.sum(responsibilities, dim=0) + self.eps)
                )
        weighted_step_size = weighted_step_size.unsqueeze(1)
        self.suff_mean = (weighted_step_size * self.suff_mean
                        + ((1-weighted_step_size)/(1-self.step_size))
                        * torch.einsum('bk,bd->kd', responsibilities, Z)
                        )
        self.suff_var = (weighted_step_size * self.suff_var
                        + ((1-weighted_step_size)/(1-self.step_size))
                        * torch.einsum('bk,bd->kd', responsibilities, Z.pow(2))
                        )

    @torch.no_grad()
    @no_autocast
    def maximization_step(self):
        self.weights = self.suff_weight / (torch.sum(self.suff_weight, dim=0) + self.eps)
        
        self.means = self.suff_mean / (self.suff_weight[:, None] + self.eps)

        self.variances = (self.suff_var / self.suff_weight[:, None].add_(self.eps)
                    - (self.suff_mean / self.suff_weight[:, None].add_(self.eps)).pow(2)
                    ).clamp_(min=self.eps) # NOTE: Due to numerical instabilities some variance values can sometime become negatie, we clamp it to avoid issues in sampling
        

        dist.all_reduce(self.means, op=dist.ReduceOp.SUM)
        self.means /= self.world_size

        dist.all_reduce(self.variances, op=dist.ReduceOp.SUM)
        self.variances /= self.world_size

        dist.all_reduce(self.weights, op=dist.ReduceOp.SUM)
        self.weights /= self.world_size
    
    @torch.no_grad()
    @no_autocast
    def EM_algorithm(self, Z, it=0, step_size_scheduling = False):
        if step_size_scheduling:
            self.step_size = 0.99 - 1/(self.forgetting_factor_increment*it + self.forgetting_factor_intercept)

        if self.use_partitioning:
            self.create_partitions(Z.device)
        # E-step
        responsibility_statistics = self.expectation_step(Z)
        # M-step
        self.maximization_step()
        return responsibility_statistics
    
    @torch.no_grad()
    @no_autocast
    def control_component_weights(self, threshold=1e-3):
        # Identify all components above threshold
        big_indices = torch.nonzero(self.weights > threshold, as_tuple=True)[0]
        if len(big_indices) == 0:
            return  # No component weight exceeds threshold

        # Sort by descending weight so we handle largest-weight components first
        weights_desc, sorted_idx = torch.sort(self.weights[big_indices], descending=True)
        big_indices = big_indices[sorted_idx]

        for i in big_indices:
            if self.weights[i] <= threshold:
                continue

            # Find index j with the smallest weight
            j = torch.argmin(self.weights)
            if j == i:
                continue

            old_weight_i = self.weights[i].item()

            # -- Reinitialize component j --

            # 1) Reinitialize the low contributing prototype
            fan_in = self.means[j].numel()  
            bound = math.sqrt(6 / fan_in)
            self.means[j] = torch.empty_like(self.means[j]).uniform_(-bound, bound)

            # 2) Reset the variance of j to 1
            self.variances[j] = 1.0

            # 3) The mixture have a tendency to let some compnonents get high norm and soak up all the responsibilities
            # To prevent this we divide by the square root of the norm
            if self.rescale_means:
                self.means[i] /= self.means[i].norm(2, dim=-1).sqrt()

            # 3) Split i's weight evenly between i and j
            half_weight = old_weight_i / 2.0
            self.weights[i] = half_weight
            self.weights[j] = half_weight

            # -- Update sufficient statistics so online GMM is consistent --

            # Sufficient weight
            old_suff_weight_i = self.suff_weight[i].item()
            half_suff_weight = old_suff_weight_i / 2.0
            self.suff_weight[i] = half_suff_weight
            self.suff_weight[j] = half_suff_weight

            # Recompute suff_mean for i and j
            self.suff_mean[i] = self.means[i] * self.suff_weight[i]
            self.suff_mean[j] = self.means[j] * self.suff_weight[j]

            # Recompute suff_var for i and j
            self.suff_var[i] = (
                self.variances[i] * self.suff_weight[i]
                + self.suff_mean[i].pow(2) / (self.suff_weight[i] + self.eps)
            )
            self.suff_var[j] = (
                self.variances[j] * self.suff_weight[j]
                + self.suff_mean[j].pow(2) / (self.suff_weight[j] + self.eps)
            )
    
    @no_autocast
    def forward(self, z):
        # If we don't sample we simply return the means
        # Normalize means
        if self.use_partitioning:
            means = self.means[self.partition_indices]
        else:
            means = self.means
        normalized_means = means / (means.pow(2).sum(-1, keepdim=True).sqrt().clamp(min=1e-8))
        return normalized_means
