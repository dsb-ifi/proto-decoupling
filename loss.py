import torch.nn as nn
import torch
import torch.distributed as dist
import torch.nn.functional as F
from einops import rearrange


class DINOLoss(nn.Module):
    """
    Inputs
    -------
    student_output : (n_crops · B,     out_dim)
    teacher_output : (2 · B,           out_dim)
    """
    def __init__(
        self,
        n_crops: int,
        out_dim: int = 65_536,
        centering: bool = False,
        center_momentum: float = 0.9,
        use_sinkhorn: bool = False,
    ):
        super().__init__()

        self.n_crops        = n_crops
        self.n_global_crops = 2
        self.out_dim        = out_dim
        self.use_sinkhorn   = use_sinkhorn

        if centering:
            self.centering = True
            self.center_momentum = center_momentum
            self.register_buffer("center", torch.zeros(1, out_dim))
        else:
            self.centering = False

        self.world_size = dist.get_world_size()

    @staticmethod
    def _cross_entropy(t, s):
        return (-t * F.log_softmax(s, -1)).sum(-1).mean()

    # ---------------------------- forward -------------------- #
    def forward(
        self,
        student_output: torch.Tensor,   # (n_crops · B, out_dim)
        teacher_output: torch.Tensor,   # (2 · B,       out_dim)
        student_temp: float,
        teacher_temp: float,
    ) -> torch.Tensor:

        # Recover batch size and reshape to (n_crops, B, K)
        B = student_output.shape[0] // self.n_crops
        student_output = student_output.view(self.n_crops,  B, self.out_dim)
        if self.use_sinkhorn == False:
            teacher_output = teacher_output.view(self.n_global_crops, B, self.out_dim)

        student_output = student_output.float() / student_temp

        # Centering + temperature on teacher
        if self.centering:
            # Keep the raw teacher output for updating the center
            teacher_output_raw = teacher_output.clone().detach()
            teacher_output = teacher_output.float() - self.center
            
        if self.use_sinkhorn:
            teacher_output = self.sinkhorn_knopp_teacher(teacher_output, teacher_temp)
        else:
            teacher_output = teacher_output.float() / teacher_temp
            teacher_output = F.softmax(teacher_output, -1)

        # Consistency terms
        eps = torch.finfo(student_output.dtype).eps
        total_loss, n_terms = 0.0, 0
        for i in range(self.n_crops):
            for j in range(self.n_global_crops):
                if i == j:       # skip identical global views
                    continue

                total_loss += self._cross_entropy(teacher_output[j], student_output[i])
                n_terms += 1
        consistency = total_loss / n_terms

        # Update running center
        if self.centering:
            self._update_center(teacher_output_raw)

        return consistency

    @torch.no_grad()
    def _update_center(self, t_out):
        batch_center = t_out.reshape(-1, self.out_dim).mean(0)
        dist.all_reduce(batch_center)
        batch_center /= (len(t_out)*dist.get_world_size())
        self.center.mul_(self.center_momentum).add_(batch_center * (1 - self.center_momentum))
    
    @torch.no_grad()
    def sinkhorn_knopp_teacher(self, teacher_output, teacher_temp, n_iterations=3):
        teacher_output = teacher_output.float()
        world_size = dist.get_world_size() if dist.is_initialized() else 1
        Q = torch.exp(teacher_output / teacher_temp).t()  # Q is K-by-B for consistency with notations from our paper
        B = Q.shape[1] * world_size  # number of samples to assign
        K = Q.shape[0]  # how many prototypes

        # make the matrix sums to 1
        sum_Q = torch.sum(Q)
        if dist.is_initialized():
            dist.all_reduce(sum_Q)
        Q /= sum_Q

        for it in range(n_iterations):
            # normalize each row: total weight per prototype must be 1/K
            sum_of_rows = torch.sum(Q, dim=1, keepdim=True)
            if dist.is_initialized():
                dist.all_reduce(sum_of_rows)
            Q /= sum_of_rows
            Q /= K

            # normalize each column: total weight per sample must be 1/B
            Q /= torch.sum(Q, dim=0, keepdim=True)
            Q /= B

        Q *= B  # the columns must sum to 1 so that Q is an assignment
        return Q.t().view(self.n_global_crops, -1, self.out_dim)


class CARPLoss(nn.Module):
    def __init__(self,
                n_crops : int,
                out_dim : int = 65536,
                regularization_strength : float = 1.0,
                n_partitions : int = 128,
                ):
        super().__init__()
        self.n_crops = n_crops # total crops (local + global)
        self.n_global_crops = 2
        self.n_partitions = n_partitions
        self.total_n_samples = out_dim
        self.regularization_strength = regularization_strength
        self.world_size = dist.get_world_size()
    
    def cluster_loss(self, teacher_output, student_output, EPS):
        q = teacher_output
        p = torch.softmax(student_output, dim=-1)
        loss = torch.einsum("knc,knc->kn", p, q)
        loss = torch.clamp(loss, EPS, 1.0 - EPS)
        loss = -torch.log(loss).mean()
        return loss

    

    def forward(self, student_output, teacher_output, student_temp=None, teacher_temp=None):
        student_output = rearrange(
            student_output,
            'n_partitions (n_crops batch_size) n_samples -> n_crops n_partitions batch_size n_samples',
            n_crops=self.n_crops
            )

        teacher_output = rearrange(
            teacher_output,
            'n_partitions (n_crops batch_size) n_samples -> n_crops n_partitions batch_size n_samples',
            n_crops=self.n_global_crops
            )

        teacher_output = F.softmax(teacher_output, dim=-1)

        EPS = torch.finfo(student_output[0].dtype).eps
        consistency = 0
        count = 0
        for i in range(len(student_output)):
            for j, q in enumerate(teacher_output):
                # Skips the same glboal crop view
                if i == j:
                    continue
                consistency += self.cluster_loss(q, student_output[i], EPS)
                count += 1
        consistency /= count

        if self.regularization_strength > 0:
            student_output = torch.softmax(student_output, dim=-1)
            probs = torch.cat([
                rearrange(student_output,  'n_crops n_partitions batch_size partition_size -> (n_crops batch_size) n_partitions partition_size'),
                rearrange(teacher_output, 'n_crops n_partitions batch_size partition_size -> (n_crops batch_size) n_partitions partition_size')
            ], dim=0)
            # Thus far we have operated on local batches per GPU, for entropy we gather the global batch size before computing entropy
            # Similarly done in CARP implementation.
            probs = AllGather.apply(probs)
            entropy = self.kl_div(torch.mean(probs, dim=0), EPS)
            loss = consistency + self.regularization_strength*entropy
        else:
            loss = consistency
        return loss
    
    @staticmethod
    def kl_div(p, EPS):
        return (
            torch.log(torch.tensor(
                p.shape[-1], dtype=p.dtype, device=p.device))
            + torch.sum(p * torch.log(torch.clamp(p, EPS, 1.0 - EPS)), axis=-1)
        ).mean()

class AllGather(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        if (
                dist.is_available()
                and dist.is_initialized()
                and (dist.get_world_size() > 1)
        ):
            x = x.contiguous()
            outputs = [torch.zeros_like(x)
                       for _ in range(dist.get_world_size())]
            dist.all_gather(outputs, x)
            return torch.cat(outputs, 0)
        return x

    @staticmethod
    def backward(ctx, grads):
        if (
                dist.is_available()
                and dist.is_initialized()
                and (dist.get_world_size() > 1)
        ):
            s = (grads.shape[0] // dist.get_world_size()) * dist.get_rank()
            e = (grads.shape[0] // dist.get_world_size()) * \
                (dist.get_rank() + 1)
            grads = grads.contiguous()
            dist.all_reduce(grads)
            return grads[s:e]
        return grads