#include <iostream>
#include "TimelineProcessor.hpp"

int main() {
    TimelineProcessor processor;
    if (!processor.loadFromJson("data/sample_raw.json")) {
        return -1;
    }

    processor.build1FPSTimeline();

    const auto& champs = processor.getChampions();
    const auto& timeline = processor.getTimeline();

    std::cout << "Da xu ly thanh cong " << timeline.size() << " frames (1 FPS).\n";
    std::cout << "Kiem tra vi tri cua " << champs[0].champName << " (ID 1) qua tung giay:\n";

    for (const auto& frame : timeline) {
        std::cout << "Giay " << frame.second << "s -> ("
                  << frame.players[0].x << ", " << frame.players[0].z << ")\n";
    }

    return 0;
}