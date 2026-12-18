public enum Brush {
    case solid(Color)
    case gradient1d(Gradient1D)
    case gradient2d(Gradient2D)
    case texture(TextureDescriptor)
}

public struct TextureDescriptor {}
public struct Gradient1D {}
public struct Gradient2D {}
