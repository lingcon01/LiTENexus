from .base import LaMGenBase


class LaMGen_single(LaMGenBase):
    target_fields = ('target1',)

    def forward(self, x, protein_matrix1):
        return self._decode(x, protein_matrix1)
