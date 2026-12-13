#include "tool.h"
#include "cli.h"
#include <iostream>
#include <chrono>
#include <thread>
#include <sys/wait.h>
#include <unistd.h>
#include <signal.h>
#include <cstdio>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
using namespace fgt;
namespace {
#if defined(FGT_CLI_RUN_ONLY)
constexpr CliProgram program = CliProgram::Replay;
#elif defined(FGT_CLI_COMPARE_ONLY)
constexpr CliProgram program = CliProgram::Compare;
#else
constexpr CliProgram program = CliProgram::Tool;
#endif
}
struct TemporaryConfig {
    fs::path file;
    ~TemporaryConfig() { if(!file.empty()) {std::error_code error;fs::remove(file,error);} }
};
int main(int argc,char**argv) {
    // Private entry point used only by our timeout supervisor. exec reloads the
    // SDK so the worker never uses perf/driver state inherited across fork.
    const bool worker = argc > 1 && std::strcmp(argv[1], "--fgt-internal-worker") == 0;
    if(worker) { --argc; ++argv; }
#ifdef FGT_MODEL_INSPECTION
    setModelInspector(inspectModel);
#endif
    fs::path diagnostics="fused-graph-diagnostics.json";
    try {
        auto cli = parseCommandLine(program, argc, argv);
        if (cli.help) {
            std::cout << commandLineHelp(program, cli.command);
            return 0;
        }
        const auto& command = cli.command;
        auto& opts = cli.options;
        auto get=[&](const std::string&k,const std::string&def) {
            return opts.count(k)?opts[k]:def;
        };
        Config c;
        TemporaryConfig direct;
        require(!opts.count("--model")||!opts.count("--config"),"cli","Use --model or --config, not both");
        require(!opts.count("--preset")||opts.count("--model"),"cli","--preset requires --model; otherwise set preset in YAML");
        if(opts.count("--model"))require(command=="export"||command=="resolve"||command=="validate","cli","--model is supported by export, resolve and validate");
        fs::path package=get("--package","");
        if(command=="run"||command=="compare"||command=="inspect") {
            require(!package.empty(),"cli","--package is required");
            package=fs::absolute(package);
            inspectPackage(package);
            auto m=YAML::LoadFile((package/"manifest.yaml").string());
            c=loadConfig(package/m["config"].as<std::string>(),false);
            if(opts.count("--config")) {
                auto requested=loadConfig(opts["--config"],false);
                for(auto n:requested.root["graph"]["nodes"])if(n["kind"].as<std::string>()=="onnx")n["file"]=fs::absolute(requested.base/n["file"].as<std::string>()).lexically_normal().string();
                require(json(requested.root["graph"])==json(c.root["graph"]),"package","--config graph differs from the exported network");
                c.root["validation"]=YAML::Clone(requested.root["validation"]);
                for(auto kv:c.root["validation"]["inputs"]) {
                    auto node=kv.second;
                    if(node.IsSequence()) {
                        for(size_t i=0;i<node.size();++i)node[i]=fs::absolute(requested.base/node[i].as<std::string>()).string();
                    }
                    else c.root["validation"]["inputs"][kv.first.as<std::string>()]=fs::absolute(requested.base/node.as<std::string>()).string();
                }
            }
        }
        else {
            if(opts.count("--model")) {
                require(opts.count("--image"),"cli","--model requires --image");
                auto model=fs::absolute(opts["--model"]).lexically_normal();
                YAML::Node source;source["name"]=safeName(model.stem().string());source["model"]=model.string();
                source["preset"]=get("--preset","onnx");
                if(source["preset"].as<std::string>()=="yolo_detect_staged") {
                    source["preset"]="yolo_detect";
                    source["build"]["fuse_preprocess_only"]=true;
                }
                source["input"]["file"]=fs::absolute(opts["--image"]).lexically_normal().string();
                source["input"]["format"]="image";
                source["pre_process"]=defaultImagePreprocess(source["preset"].as<std::string>()=="yolo_seg");
                source["export"]["directory"]=(fs::current_path()/"artifacts"/source["name"].as<std::string>()).string();
                auto pattern=(fs::temp_directory_path()/"fgt-cli-XXXXXX.yaml").string();
                const int fd=mkstemps(pattern.data(),5);
                require(fd>=0,"io","Cannot create temporary configuration");
                close(fd);
                direct.file=pattern;
                writeYaml(direct.file,source);c=loadConfig(direct.file);
            } else {
                require(opts.count("--config"),"cli","--config or --model with --image is required");
                require(!opts.count("--image"),"cli","Set input.file in YAML, or use --model with --image");
                c=loadConfig(opts["--config"],command!="import");
            }
        }
        if((command=="run"||command=="compare")&&opts.count("--image")) {
            auto inputs=c.root["graph"]["inputs"];
            require(inputs.size()==1&&inputs[0]["encoding"].as<std::string>("tensor")=="image","cli","--image requires a graph exported with one image input");
            auto image=fs::absolute(opts["--image"]).lexically_normal();
            require(fs::is_regular_file(image),"image","Missing image: "+image.string());
            c.root["validation"]["inputs"][inputs[0]["name"].as<std::string>()]=image.string();
        }
        if(command=="resolve") {
            if(opts.count("--output")) {
                // Resolved files remain usable when written outside the source config directory.
                for(auto node:c.root["graph"]["nodes"])if(node["kind"].as<std::string>()=="onnx")node["file"]=fs::absolute(c.base/node["file"].as<std::string>()).lexically_normal().string();
                for(auto kv:c.root["validation"]["inputs"]) {
                    auto value=kv.second;
                    if(value.IsSequence())for(size_t i=0;i<value.size();++i)value[i]=fs::absolute(c.base/value[i].as<std::string>()).lexically_normal().string();
                    else c.root["validation"]["inputs"][kv.first.as<std::string>()]=fs::absolute(c.base/value.as<std::string>()).lexically_normal().string();
                }
                c.root["export"]["directory"]=fs::absolute(c.base/c.root["export"]["directory"].as<std::string>("artifacts/network")).lexically_normal().string();
                writeYaml(opts["--output"],c.root);
            } else std::cout<<c.root<<'\n';
            return 0;
        }
        if(command=="import") {
            require(opts.count("--output"),"cli","--output required");
            for(auto n:c.root["graph"]["nodes"])if(n["kind"].as<std::string>()=="onnx")n["file"]=fs::absolute(c.base/n["file"].as<std::string>()).string();
            for(auto kv:c.root["validation"]["inputs"]) {
                auto files=kv.second;
                if(files.IsSequence()) {
                    for(size_t i=0;i<files.size();++i)files[i]=fs::absolute(c.base/files[i].as<std::string>()).string();
                }
                else c.root["validation"]["inputs"][kv.first.as<std::string>()]=fs::absolute(c.base/files.as<std::string>()).string();
            }
            writeYaml(opts["--output"],c.root);
            return 0;
        }
        if(package.empty())package=fs::absolute(c.base/c.root["export"]["directory"].as<std::string>("artifacts/network"));
        auto selection=command=="validate"?get("--level","engine"):command=="export"?get("--variants","all"):get("--variant","fused-ir");
        if(command=="validate"&&selection=="schema") {
            std::cout<<"Schema/DAG validation passed: "<<c.nodes.size()<<" nodes\n";
            return 0;
        }
        if(command=="inspect") {
            std::cout<<"Package inventory verified\n";
            return 0;
        }
        int warmup=std::stoi(get("--warmup",std::to_string(c.root["validation"]["warmup"].as<int>(10)))),iterations=std::stoi(get("--iterations",std::to_string(c.root["validation"]["iterations"].as<int>(100))));
        require(warmup>=0&&iterations>0,"cli","Invalid benchmark count");
        int timeout=std::stoi(get("--timeout",std::to_string(c.root["build"]["timeout_seconds"].as<int>(300))));
        require(timeout>0,"cli","Timeout must be positive");
        auto log=package.string()+"."+command+".log";
        diagnostics=package.string()+"."+command+".diagnostics.json";
        if(!package.parent_path().empty())fs::create_directories(package.parent_path());
        std::cout.flush();
        if(worker) {
            int result=1;
            try {
                result=execute(command,c,package,selection,warmup,iterations);
            }
            catch(const Error&e) {
                YAML::Node d;
                d["phase"]=e.phase;
                d["code"]=e.phase+"_failed";
                d["node"]=e.node;
                d["message"]=e.what();
                d["log_file"]=log;
                writeJson(diagnostics,d);
                std::cerr<<e.what()<<'\n';
            }
            catch(const std::exception&e) {
                YAML::Node d;
                d["phase"]="exception";
                d["message"]=e.what();
                d["log_file"]=log;
                writeJson(diagnostics,d);
                std::cerr<<e.what()<<'\n';
            }
            // _exit bypasses main's local destructors as well as global ones.
            if(!direct.file.empty()) { std::error_code error; fs::remove(direct.file,error); }
            std::cout.flush();
            std::cerr.flush();
            // execute() has returned/unwound: its Device finalized the trace.
            // Compiler-registered plugin globals may still query the driver in
            // their exit callbacks. Do not run them after rppExit deinitialized it.
            _exit(result);
        }
        // Prepare argv before fork; the child only performs async-signal-safe
        // descriptor operations and exec. Preserve LD_PRELOAD and all CLI args.
        std::vector<char*> workerArgs{argv[0], const_cast<char*>("--fgt-internal-worker")};
        for(int i=1;i<argc;++i)workerArgs.push_back(argv[i]);
        workerArgs.push_back(nullptr);
        const int logFd=open(log.c_str(),O_WRONLY|O_CREAT|O_TRUNC|O_CLOEXEC,0666);
        require(logFd>=0,"process","Cannot open worker log: "+log);
        pid_t pid=fork();
        if(pid<0) {
            close(logFd);
            throw Error("process","fork failed");
        }
        if(pid==0) {
            if(dup2(logFd,STDERR_FILENO)<0)_exit(125);
            if(logFd!=STDERR_FILENO)close(logFd);
            else fcntl(STDERR_FILENO,F_SETFD,0);
            execv("/proc/self/exe",workerArgs.data());
            const char message[]="Failed to exec Graph IR worker\n";
            if(write(STDERR_FILENO,message,sizeof(message)-1)<0)_exit(126);
            _exit(126);
        }
        close(logFd);
        int status=0;
        auto deadline=std::chrono::steady_clock::now()+std::chrono::seconds(timeout);
        for(;;) {
            pid_t waited=waitpid(pid,&status,WNOHANG);
            if(waited==pid)break;
            if(waited<0) {
                if(errno==EINTR)continue;
                throw Error("process","waitpid failed");
            }
            if(std::chrono::steady_clock::now()>deadline) {
                kill(pid,SIGTERM);
                std::this_thread::sleep_for(std::chrono::milliseconds(200));
                if(waitpid(pid,&status,WNOHANG)==0) {
                    kill(pid,SIGKILL);
                    waitpid(pid,&status,0);
                }
                throw Error("process","BUILD_OR_EXECUTION_TIMEOUT; log: "+log);
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        if(!WIFEXITED(status))throw Error("process","Worker terminated by signal "+std::to_string(WTERMSIG(status))+"; log: "+log);
        if(WEXITSTATUS(status)!=0&&!fs::exists(diagnostics)) {
            YAML::Node d;
            d["phase"]=command;
            d["code"]=WEXITSTATUS(status)==2?"correctness_failed":"worker_failed";
            d["message"]="See command log and reports/summary.json";
            d["log_file"]=log;
            writeJson(diagnostics,d);
        }
        if(WEXITSTATUS(status)!=0)std::cerr<<"Failed; log: "<<log<<" diagnostics: "<<diagnostics<<'\n';
        return WEXITSTATUS(status);
    }
    catch(const Error&e) {
        YAML::Node d;
        d["phase"]=e.phase;
        d["code"]=e.phase+"_failed";
        d["node"]=e.node;
        d["message"]=e.what();
        try {
            writeJson(diagnostics,d);
        }
        catch(...) {
        }
        std::cerr<<e.phase<<": "<<e.what()<<'\n';
        return 1;
    }
    catch(const std::exception&e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
