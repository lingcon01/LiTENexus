from .base import LaMGenBase


class LaMGen_dual(LaMGenBase):
    target_fields = ('target1', 'target2')

    def forward(self, x, protein_matrix1, protein_matrix2):
        return self._decode(x, protein_matrix1, protein_matrix2)
