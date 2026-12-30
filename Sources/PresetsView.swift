import SwiftUI
import UIKit

/// The look of every JPG (Settings > Presets). The raw values are saved and, as numbers, are the bridge's film presets
/// (core/film_look): 0 = the standard look alone.
enum JPGPreset: Int, CaseIterable, Identifiable {
    case standard = 0
    case film1 = 1
    case film2 = 2
    case film3 = 3

    static let defaultsKey = "JPGPreset"

    var id: Int { rawValue }

    var title: String {
        switch self {
        case .standard: return "Standard"
        case .film1: return "Film1"
        case .film2: return "Film2"
        case .film3: return "Film3"
        }
    }

    var detail: String {
        switch self {
        case .standard: return "The normal JPG look"
        case .film1: return "Teal skies, creamy highlights, light grain"
        case .film2: return "Muted and matte, soft whites, light grain"
        case .film3: return "Warm and faded, brown shadows, light grain"
        }
    }
}

/// Every preset as a card; tapping one makes it the look of all JPGs from then on.
struct PresetsView: View {
    @ObservedObject var cam: CameraModel
    @State private var samples: [Int: UIImage] = [:]

    private let columns = [GridItem(.flexible(), spacing: 14), GridItem(.flexible(), spacing: 14)]

    var body: some View {
        ScrollView {
            LazyVGrid(columns: columns, spacing: 14) {
                ForEach(JPGPreset.allCases) { preset in
                    Button {
                        cam.jpgPreset = preset
                    } label: {
                        card(preset)
                    }
                    .buttonStyle(.plain)
                    .accessibilityAddTraits(cam.jpgPreset == preset ? .isSelected : [])
                }
            }
            .padding(16)
            Text("The selected preset is used for every JPG you take and is remembered the next time you open the app. DNG files are not changed.")
                .font(.footnote)
                .foregroundColor(MD3.onSurfaceVariant)
                .padding(.horizontal, 20)
                .padding(.bottom, 24)
        }
        .background(MD3.surface.ignoresSafeArea())
        .navigationTitle("Presets")
        .navigationBarTitleDisplayMode(.inline)
        .onAppear(perform: makeSamples)
    }

    private func card(_ preset: JPGPreset) -> some View {
        let selected = cam.jpgPreset == preset
        return VStack(alignment: .leading, spacing: 0) {
            ZStack {
                MD3.surfaceContainerHigh
                if let image = samples[preset.rawValue] {
                    Image(uiImage: image)
                        .resizable()
                        .scaledToFill()
                }
            }
            .aspectRatio(4.0 / 3.0, contentMode: .fit)
            .clipped()
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(preset.title)
                        .font(.headline)
                        .foregroundColor(MD3.onSurface)
                    Spacer()
                    Image(systemName: selected ? "checkmark.circle.fill" : "circle")
                        .foregroundColor(selected ? MD3.primary : MD3.outline)
                }
                Text(preset.detail)
                    .font(.caption)
                    .foregroundColor(MD3.onSurfaceVariant)
                    .twoLines()
            }
            .padding(12)
        }
        .background(MD3.surfaceContainer)
        .clipShape(RoundedRectangle(cornerRadius: MD3.cornerMedium, style: .continuous))
        .overlay(
            RoundedRectangle(cornerRadius: MD3.cornerMedium, style: .continuous)
                .strokeBorder(selected ? MD3.primary : Color.clear, lineWidth: 2.5)
        )
        .contentShape(Rectangle())
    }

    /// The cards' pictures: one drawn scene through each preset's real colours.
    private func makeSamples() {
        guard samples.isEmpty else { return }
        DispatchQueue.global(qos: .userInitiated).async {
            let scene = Self.sampleScene()
            var made: [Int: UIImage] = [:]
            for preset in JPGPreset.allCases {
                made[preset.rawValue] = preset == .standard
                    ? scene : (SRBridge.filmPreview(of: scene, preset: preset.rawValue) ?? scene)
            }
            DispatchQueue.main.async { samples = made }
        }
    }

    private static func sampleScene() -> UIImage {
        let format = UIGraphicsImageRendererFormat()
        format.scale = 1
        format.opaque = true
        format.preferredRange = .standard
        let size = CGSize(width: 480, height: 360)
        return UIGraphicsImageRenderer(size: size, format: format).image { context in
            let c = context.cgContext
            func rgb(_ r: CGFloat, _ g: CGFloat, _ b: CGFloat) -> UIColor {
                UIColor(red: r / 255, green: g / 255, blue: b / 255, alpha: 1)
            }
            func gradient(_ top: UIColor, _ bottom: UIColor, _ y0: CGFloat, _ y1: CGFloat) {
                if let g = CGGradient(colorsSpace: CGColorSpace(name: CGColorSpace.sRGB),
                                      colors: [top.cgColor, bottom.cgColor] as CFArray, locations: [0, 1]) {
                    c.drawLinearGradient(g, start: CGPoint(x: 0, y: y0), end: CGPoint(x: 0, y: y1), options: [])
                }
            }
            func shape(_ points: [(CGFloat, CGFloat)], _ top: UIColor, _ bottom: UIColor, _ y0: CGFloat, _ y1: CGFloat) {
                c.saveGState()
                c.beginPath()
                c.addLines(between: points.map { CGPoint(x: $0.0, y: $0.1) })
                c.closePath()
                c.clip()
                gradient(top, bottom, y0, y1)
                c.restoreGState()
            }
            func ovals(_ list: [(CGFloat, CGFloat, CGFloat, CGFloat)], _ color: UIColor) {
                color.setFill()
                for o in list { c.fillEllipse(in: CGRect(x: o.0, y: o.1, width: o.2, height: o.3)) }
            }
            gradient(rgb(38, 84, 142), rgb(150, 192, 222), 0, 215)
            ovals([(290, 62, 90, 46), (335, 44, 84, 62), (385, 66, 80, 40)], rgb(238, 240, 242))
            shape([(0, 190), (90, 128), (160, 172), (250, 110), (350, 176), (420, 142), (480, 170), (480, 240), (0, 240)],
                  rgb(92, 106, 126), rgb(128, 132, 128), 110, 240)
            shape([(0, 215), (180, 196), (480, 214), (480, 300), (0, 300)], rgb(186, 164, 96), rgb(150, 132, 72), 196, 300)
            // house
            shape([(150, 190), (262, 190), (262, 268), (150, 268)], rgb(226, 212, 190), rgb(196, 178, 154), 190, 268)
            shape([(138, 192), (206, 146), (274, 192)], rgb(178, 86, 62), rgb(142, 62, 46), 146, 192)
            shape([(172, 212), (194, 212), (194, 236), (172, 236)], rgb(52, 60, 70), rgb(34, 40, 48), 212, 236)
            shape([(220, 212), (242, 212), (242, 268), (220, 268)], rgb(74, 108, 118), rgb(52, 80, 90), 212, 268)
            // trees
            ovals([(300, 168, 84, 96), (350, 150, 96, 112), (24, 176, 90, 92)], rgb(74, 98, 48))
            ovals([(312, 172, 48, 44), (370, 158, 50, 46), (38, 182, 44, 40)], rgb(122, 142, 62))
            ovals([(408, 184, 70, 78)], rgb(204, 150, 44))
            // road and the shadow in front
            shape([(0, 262), (480, 254), (480, 360), (0, 360)], rgb(168, 162, 154), rgb(136, 132, 128), 254, 360)
            shape([(0, 306), (210, 292), (480, 330), (480, 360), (0, 360)], rgb(48, 52, 62), rgb(20, 22, 28), 292, 360)
        }
    }
}

private extension View {
    /// Two lines of room even for a short text, so that all cards are equally high (iOS 16 and later).
    @ViewBuilder
    func twoLines() -> some View {
        if #available(iOS 16.0, *) {
            lineLimit(2, reservesSpace: true)
        } else {
            lineLimit(2)
        }
    }
}
