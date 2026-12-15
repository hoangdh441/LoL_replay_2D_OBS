#include <iostream>
#include <string>
#include "TimelineProcessor.hpp"

int main(int argc, char* argv[]) {
    std::string inputPath = (argc >= 2) ? argv[1] : "data/sample_raw.json";
    std::string outputPath = (argc >= 3) ? argv[2] : "output/timeline_1fps.json";

    TimelineProcessor processor;
    if (!processor.loadFromJson(inputPath)) {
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

    if (!processor.export1FPSToJson(outputPath)) {
        return -1;
    }
    std::cout << "Da xuat timeline 1 FPS cua 10 nguoi choi ra: " << outputPath << "\n";

    return 0;
}