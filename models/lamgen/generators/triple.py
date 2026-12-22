from .base import LaMGenBase


class LaMGen_triple(LaMGenBase):
    target_fields = ('target1', 'target2', 'target3')

    def forward(self, x, protein_matrix1, protein_matrix2, protein_matrix3):
        return self._decode(x, protein_matrix1, protein_matrix2, protein_matrix3)
