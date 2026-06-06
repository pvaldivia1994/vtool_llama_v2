class VToolLlamaV2Error(Exception):
    pass


class ModelNotFoundError(VToolLlamaV2Error):
    pass


class InvalidModelError(VToolLlamaV2Error):
    pass


class OOMError(VToolLlamaV2Error):
    pass


class EmptyPromptError(VToolLlamaV2Error):
    pass


class ConfigError(VToolLlamaV2Error):
    pass


class InferenceError(VToolLlamaV2Error):
    pass


class ModelNotLoadedError(VToolLlamaV2Error):
    pass
