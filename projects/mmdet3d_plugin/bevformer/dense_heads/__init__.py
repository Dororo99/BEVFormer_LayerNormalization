from .bevformer_head import BEVFormerHead, BEVFormerHead_GroupDETR
try:
    from .bev_head import BEVHead
except Exception:
    BEVHead = None
