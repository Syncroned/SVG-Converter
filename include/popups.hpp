#pragma once

#include <Geode/Geode.hpp>
#include <Geode/ui/SliderNode.hpp>
#include <svg.hpp>

class ImportPopup : public geode::Popup {
public:
    static ImportPopup* create(asp::fs::Path file);

    svg::ConvertOptions getOptions();
    asp::fs::Path getFile();

    CloseEvent getListenForClose();

protected:
    asp::fs::Path m_file;
    svg::ConvertOptions m_options;

    geode::TextInput* m_layerInput = nullptr;
    geode::Label* m_qualityPresetLabel = nullptr;
    geode::SliderNode* m_qualitySlider = nullptr;
    geode::TextInput* m_qualityInput = nullptr;
    geode::Label* m_backendLabel = nullptr;

    // exact-backend quality row nodes, hidden in legacy mode
    std::vector<CCNode*> m_exactQualityNodes;
    // legacy-backend quality row nodes, hidden in exact mode
    std::vector<CCNode*> m_legacyQualityNodes;

    bool init(asp::fs::Path file);

    void cycleBackend(int direction);
    void cycleQualityPreset(int direction);
    void applyBackendVisibility();
    void updateLegacyQuality(float value, bool updateSlider, bool updateInput);

    void onLayerInput(CCObject*);
    void onLayerFocusChange(CCObject*, geode::TextInput::FocusState const&);
};
