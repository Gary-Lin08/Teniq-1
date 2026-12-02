//
//  ModelRuntime.swift
//  Tennis AI
//
//  Created by Codex on 2026/3/11.
//

import CoreML
import CoreVideo
import Foundation

struct LoadedOnDeviceModel {
    let name: String
    let model: MLModel
}

struct ModelIODescriptor: Identifiable, Equatable {
    let id: String
    let name: String
    let type: String
    let detail: String

    init(name: String, type: String, detail: String) {
        self.id = "\(name)|\(type)|\(detail)"
        self.name = name
        self.type = type
        self.detail = detail
    }
}

struct LoadedModelDiagnostics: Equatable {
    let modelName: String
    let inputDescriptors: [ModelIODescriptor]
    let outputDescriptors: [ModelIODescriptor]

    static func from(modelName: String, model: MLModel) -> LoadedModelDiagnostics {
        let description = model.modelDescription
        var inputDescriptors: [ModelIODescriptor] = []
        for name in description.inputDescriptionsByName.keys.sorted() {
            if let feature = description.inputDescriptionsByName[name] {
                inputDescriptors.append(describe(name: name, feature: feature))
            }
        }

        var outputDescriptors: [ModelIODescriptor] = []
        for name in description.outputDescriptionsByName.keys.sorted() {
            if let feature = description.outputDescriptionsByName[name] {
                outputDescriptors.append(describe(name: name, feature: feature))
            }
        }

        return LoadedModelDiagnostics(
            modelName: modelName,
            inputDescriptors: inputDescriptors,
            outputDescriptors: outputDescriptors
        )
    }

    private static func describe(name: String, feature: MLFeatureDescription) -> ModelIODescriptor {
        switch feature.type {
        case .image:
            let width = feature.imageConstraint?.pixelsWide ?? 0
            let height = feature.imageConstraint?.pixelsHigh ?? 0
            let channels = feature.imageConstraint?.pixelFormatType == kCVPixelFormatType_OneComponent8 ? "Grayscale" : "Color"
            return ModelIODescriptor(
                name: name,
                type: "image",
                detail: "\(max(width, 1))x\(max(height, 1)) \(channels)"
            )
        case .multiArray:
            if let constraint = feature.multiArrayConstraint {
                let shape = constraint.shape.map { String(Int(truncating: $0)) }.joined(separator: "x")
                return ModelIODescriptor(
                    name: name,
                    type: "multiArray",
                    detail: "shape \(shape), \(constraint.dataType.label)"
                )
            }
            return ModelIODescriptor(name: name, type: "multiArray", detail: "No constraints declared")
        case .string:
            return ModelIODescriptor(name: name, type: "string", detail: "Text")
        case .int64:
            return ModelIODescriptor(name: name, type: "int64", detail: "Integer")
        case .double:
            return ModelIODescriptor(name: name, type: "double", detail: "Floating point")
        case .dictionary:
            return ModelIODescriptor(name: name, type: "dictionary", detail: "Dictionary")
        case .sequence:
            return ModelIODescriptor(name: name, type: "sequence", detail: "Sequence")
        case .state:
            return ModelIODescriptor(name: name, type: "state", detail: "State")
        case .invalid:
            return ModelIODescriptor(name: name, type: "invalid", detail: "Invalid")
        @unknown default:
            return ModelIODescriptor(name: name, type: "unknown", detail: "Unknown")
        }
    }
}

extension MLMultiArrayDataType {
    var label: String {
        switch self {
        case .double:
            return "double"
        case .float32:
            return "float32"
        case .float16:
            return "float16"
        case .int32:
            return "int32"
        case .int8:
            return "int8"
        @unknown default:
            return "unknown"
        }
    }
}

enum OnDeviceModelStatus: Equatable {
    case checking
    case ready(modelName: String)
    case missing(expectedNames: [String])
    case failed(message: String)

    var isReady: Bool {
        if case .ready = self {
            return true
        }
        return false
    }

    var summaryTitle: String {
        switch self {
        case .checking:
            return "Initializing local model"
        case .ready:
            return "Local model ready"
        case .missing:
            return "Local model missing"
        case .failed:
            return "Local model failed to load"
        }
    }

    var detail: String {
        switch self {
        case .checking:
            return "Loading the Core ML model from the app bundle. Please try again shortly."
        case .ready(let modelName):
            return "Loaded \(modelName).mlmodelc for on-device inference."
        case .missing(let expectedNames):
            let preferredName = expectedNames.first ?? "TrackNet"
            return "Add \(preferredName).mlmodel to the Tennis AI target. Xcode will compile it to .mlmodelc."
        case .failed(let message):
            return message
        }
    }

    var uploadBlockedMessage: String? {
        switch self {
        case .ready:
            return nil
        case .checking:
            return "The local model is initializing. Please try again shortly."
        case .missing(let expectedNames):
            let preferredName = expectedNames.first ?? "TrackNet"
            return "Local model missing. Add \(preferredName).mlmodel to the app and include it in the Tennis AI target."
        case .failed(let message):
            return "Could not load the local model. \(message)"
        }
    }
}

enum OnDeviceModelLoaderError: LocalizedError {
    case noModelFound(expectedNames: [String])
    case unexpectedModelsFound(expectedNames: [String], foundNames: [String])
    case loadFailed(modelName: String, reason: String)

    var errorDescription: String? {
        switch self {
        case .noModelFound(let expectedNames):
            let names = expectedNames.joined(separator: ", ")
            return "No supported model found in the app bundle. Candidates: \(names)."
        case .unexpectedModelsFound(let expectedNames, let foundNames):
            let expected = expectedNames.joined(separator: ", ")
            let found = foundNames.joined(separator: ", ")
            return "Core ML model names in the app bundle do not match. Expected \(expected) and found \(found)."
        case .loadFailed(let modelName, let reason):
            return "Could not load \(modelName).mlmodelc. \(reason)"
        }
    }
}

struct OnDeviceModelLoader {
    let bundle: Bundle
    let expectedModelNames: [String]

    init(
        bundle: Bundle = .main,
        expectedModelNames: [String] = ["TrackNet", "TrackNetTennis", "TennisTrackNet"]
    ) {
        self.bundle = bundle
        self.expectedModelNames = expectedModelNames
    }

    func loadFirstAvailableModel() throws -> LoadedOnDeviceModel {
        for modelName in expectedModelNames {
            if let url = bundle.url(forResource: modelName, withExtension: "mlmodelc") {
                return try loadModel(at: url, modelName: modelName)
            }
        }

        let availableModelNames = bundle
            .urls(forResourcesWithExtension: "mlmodelc", subdirectory: nil)?
            .map { $0.deletingPathExtension().lastPathComponent }
            .sorted()
            ?? []
        if !availableModelNames.isEmpty {
            throw OnDeviceModelLoaderError.unexpectedModelsFound(
                expectedNames: expectedModelNames,
                foundNames: availableModelNames
            )
        }

        throw OnDeviceModelLoaderError.noModelFound(expectedNames: expectedModelNames)
    }

    private func loadModel(at url: URL, modelName: String) throws -> LoadedOnDeviceModel {
        do {
            let model = try MLModel(contentsOf: url, configuration: MLModelConfiguration())
            return LoadedOnDeviceModel(name: modelName, model: model)
        } catch {
            throw OnDeviceModelLoaderError.loadFailed(
                modelName: modelName,
                reason: error.localizedDescription
            )
        }
    }
}
