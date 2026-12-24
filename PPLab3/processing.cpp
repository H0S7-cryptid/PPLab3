#include "processing.h"
#include "console.h"
#include "file_io.h"
#include "gcd.h"

#include <exception>
#include <stdexcept>
#include <omp.h>
#include <thread>

namespace {
	class OpenMPLock {
	public:
		omp_lock_t value;
		OpenMPLock() { omp_init_lock(&value); }
		~OpenMPLock() { omp_destroy_lock(&value); }
		OpenMPLock(const OpenMPLock&) = delete;
		OpenMPLock& operator=(const OpenMPLock&) = delete;
	};

	class LockGuard {
		OpenMPLock& lock;
	public:
		explicit LockGuard(OpenMPLock& value) : lock(value) { omp_set_lock(&lock.value); }
		~LockGuard() { omp_unset_lock(&lock.value); }
		LockGuard(const LockGuard&) = delete;
		LockGuard& operator=(const LockGuard&) = delete;
	};

	struct SharedState {
		Files& files;
		const Settings& settings;
		Clock::time_point started = Clock::now();
		OpenMPLock inputMutex{};
		OpenMPLock outputMutex{};
		OpenMPLock errorMutex{};
		bool stopped = false;
		std::exception_ptr workerError{};
	};

	bool isStopped(SharedState& state) {
		LockGuard lock(state.errorMutex);
		return state.stopped;
	}

	bool takeTask(SharedState& state, std::size_t worker, Task& task) {
		printEvent(state.started, worker, "Ожидание доступа к входному файлу.");
		LockGuard lock(state.inputMutex);
		
		if (isStopped(state) || !readTask(state.files, task)) {
			return false;
		}
		
		printEvent(state.started, worker, "Чтение задачи из строки " + std::to_string(task.line) + '.');
		if (state.settings.scenario == 1) {
			// Медленное чтение занимает общий входной файл.
			std::this_thread::sleep_for(std::chrono::milliseconds(80));
		}
		return true;
	}

	void flushBuffer(SharedState& state, std::size_t worker, std::vector<Result>& buffer, Statistics& statistics) {
		if (buffer.empty() || isStopped(state)) {
			return;
		}
		
		printEvent(state.started, worker, "Ожидание записи порции из "
			+ std::to_string(buffer.size()) + " результатов.");
		
		{
			LockGuard lock(state.outputMutex);
			printEvent(state.started, worker, "Запись порции в общий файл.");
			
			if (state.settings.scenario == 3) {
				std::this_thread::sleep_for(std::chrono::milliseconds(80));
			}
			
			writeResults(state.files, buffer, worker);
			printEvent(state.started, worker, "Порция записана: " + std::to_string(buffer.size()) + '.');
		}
		
		++statistics.batches;
		buffer.clear();
	}

	void runWorker(SharedState& state, std::size_t index, Statistics& statistics) {
		const auto worker = index + 1;
		try {
			std::vector<Result> buffer;
			buffer.reserve(state.settings.batchSize);
			Task task{};

			while (!isStopped(state) && takeTask(state, worker, task)) {
				printEvent(state.started, worker, "Вычисление НОД для строки " + std::to_string(task.line) + '.');
				
				if (state.settings.scenario == 2 && index == 0) {
					std::this_thread::sleep_for(std::chrono::milliseconds(200));
				}

				const auto value = gcd(task.a, task.b);
				buffer.push_back({ task, value });
				++statistics.tasks;
				
				printEvent(state.started, worker, "Строка " + std::to_string(task.line)
					+ ": НОД(" + std::to_string(task.a) + ", " + std::to_string(task.b)
					+ ") = " + std::to_string(value));
				
				if (buffer.size() == state.settings.batchSize) {
					flushBuffer(state, worker, buffer, statistics);
				}
			}

			flushBuffer(state, worker, buffer, statistics);
			printEvent(state.started, worker, "Работа завершена.");
		}
		catch (...) {
			LockGuard lock(state.errorMutex);
			state.stopped = true;

			if (!state.workerError) {
				state.workerError = std::current_exception();
			}
		}
	}

	void runWorkers(SharedState& state, std::vector<Statistics>& statistics) {
		const int threads = static_cast<int>(state.settings.threadCount);
		#pragma omp parallel num_threads(threads) shared(state, statistics)
		{
			#pragma omp single
			statistics.resize(omp_get_num_threads());

			const auto index = static_cast<std::size_t>(omp_get_thread_num());
			runWorker(state, index, statistics[index]);
		}
		if (state.workerError) {
			std::rethrow_exception(state.workerError);
		}
	}
}

RunSummary calculate(const Settings& settings) {
	if (settings.threadCount == 0 || settings.threadCount > 64
		|| settings.batchSize == 0 || settings.batchSize > 10000
		|| settings.scenario < 0 || settings.scenario > 3) {
		throw std::invalid_argument("Некорректные параметры расчёта НОД.");
	}
	auto files = openFiles(settings);

	SharedState state{ files, settings };
	
	RunSummary summary;
	summary.statistics.resize(settings.threadCount);
	
	runWorkers(state, summary.statistics);
	closeOutput(files);
	
	summary.elapsedMs = std::chrono::duration_cast<std::chrono::milliseconds>(
		Clock::now() - state.started).count();
	
	return summary;
}
