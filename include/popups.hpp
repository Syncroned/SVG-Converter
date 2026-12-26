#pragma once

#include <Geode/Geode.hpp>
#include <svg.hpp>

class ImportPopup : public geode::Popup {
public:
    static ImportPopup* create(svg::Parser parser, svg::Renderer renderer);

    std::pair<svg::Parser, svg::Renderer> getSettings(); 

    CloseEvent getListenForClose();

protected:
    svg::Parser m_parser;
    svg::Renderer m_renderer;

    geode::TextInput* m_layerInput;

    bool init(svg::Parser parser, svg::Renderer renderer);

    void onLayerInput(CCObject*);
    void onLayerFocusChange(CCObject*,geode::TextInput::FocusState const&);
};
