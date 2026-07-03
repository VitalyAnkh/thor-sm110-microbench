#pragma once

#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>

namespace thor {

inline std::string json_escape(const std::string& value) {
  std::ostringstream out;
  for (char ch : value) {
    switch (ch) {
      case '\\':
        out << "\\\\";
        break;
      case '"':
        out << "\\\"";
        break;
      case '\n':
        out << "\\n";
        break;
      case '\r':
        out << "\\r";
        break;
      case '\t':
        out << "\\t";
        break;
      default:
        out << ch;
        break;
    }
  }
  return out.str();
}

class Output {
 public:
  explicit Output(const std::string& path) {
    if (!path.empty()) {
      file_.open(path);
      stream_ = &file_;
    } else {
      stream_ = &std::cout;
    }
  }

  std::ostream& stream() { return *stream_; }

 private:
  std::ofstream file_;
  std::ostream* stream_ = nullptr;
};

inline void write_latency_record(std::ostream& out, const std::string& case_name,
                                 const std::string& method, const std::string& arch,
                                 int repetition, unsigned long long cycles,
                                 int payload_instructions, const std::string& opcode,
                                 bool valid_sass_assumption) {
  out << "{"
      << "\"case\":\"" << json_escape(case_name) << "\","
      << "\"method\":\"" << json_escape(method) << "\","
      << "\"arch\":\"" << json_escape(arch) << "\","
      << "\"repetition\":" << repetition << ","
      << "\"cycles\":" << cycles << ","
      << "\"payload_instructions\":" << payload_instructions << ","
      << "\"sass_opcode\":\"" << json_escape(opcode) << "\","
      << "\"valid_sass\":" << (valid_sass_assumption ? "true" : "false")
      << "}\n";
}

inline void write_status_record(std::ostream& out, const std::string& case_name,
                                const std::string& status, const std::string& notes) {
  out << "{"
      << "\"case\":\"" << json_escape(case_name) << "\","
      << "\"status\":\"" << json_escape(status) << "\","
      << "\"notes\":[\"" << json_escape(notes) << "\"]"
      << "}\n";
}

}  // namespace thor
